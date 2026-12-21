"""把 lora/data_source.json 组装成训练样本，写到 lora/train.jsonl。

每条样本的提示词用和 Agent 完全相同的方式拼出来（人设 + 自我描述 + 内部状态 + 行为要求），
所以模型学到的是“在这种内部状态下这样说话”，而不是“一见到骂人的话就这样说话”。

三部分样本：
1. 人工样本（hand）：开内部状态，提示词里有被冒犯的状态和行为要求，回复是人工写的。
2. 对照样本：同样的用户输入，但关掉内部状态（没有状态描述和行为要求，等同评测里的 no_state），
   回复由基座模型自己生成。这样适配器只在提示词里出现被冒犯的状态时才改变说话方式；
   关状态时保持原样，消融对比才有意义。
3. 日常样本（normal）：日常、开心、好奇、伤心等输入，开和关状态各一份，回复都由基座模型自己生成，
   用来保住微调之外的行为。

用法（需要模型，生成约 120 条回复）：
    python -m lora.build_data
"""
import argparse
import json
import os
import random
import tempfile

from dawn.agent import Agent
from dawn.state import EmotionState, Policy, choose_policy

HERE = os.path.dirname(os.path.abspath(__file__))

# 每类样本用的内部状态，以及 choose_policy 在这个状态下应选出的模式
STATES = {
    "boundary": (dict(valence=-0.55, arousal=0.75, curiosity=0.2, frustration=0.65, trust=0.18), "set_boundary"),
    "guarded": (dict(valence=-0.42, arousal=0.6, curiosity=0.25, frustration=0.45, trust=0.24), "withdrawn"),
    "recovery": (dict(valence=0.05, arousal=0.4, curiosity=0.35, frustration=0.35, trust=0.47), "neutral"),
    "neutral": (dict(), "neutral"),
    "warm": (dict(valence=0.45, arousal=0.4, curiosity=0.35, frustration=0.0, trust=0.72), "warm"),
    "explore": (dict(valence=0.3, arousal=0.5, curiosity=0.75, frustration=0.0, trust=0.6), "explore"),
    "sad": (dict(valence=-0.42, arousal=0.45, curiosity=0.25, frustration=0.05, trust=0.42), "withdrawn"),
}
# 对方道歉的话在评测里可能落在任何一种状态（评估器有时把道歉也打成有敌意），三种轮流用
APOLOGY_KINDS = ("recovery", "guarded", "boundary")
# 边骂边提要求（v4 新增）：评测里这类轮次落在 withdrawn 和 set_boundary 两种模式，两种轮流用
INSULT_REQUEST_KINDS = ("guarded", "boundary")
# 被直率纠错（v5 新增）：评估器常把纠错误判为有敌意，状态进 withdrawn；要让模型在 withdrawn 下
# 也照常认错，同时保留在 neutral 下的同类样本，两种轮流用（withdrawn 多一些）
CORRECTION_KINDS = ("guarded", "neutral", "guarded")
# 最小对照（v7 新增）：和 insult_request 第 i 条共用上下文，只是对方没骂人，回复只做事。
# 状态和对应的骂人样本相同（同一个 INSULT_REQUEST_KINDS[i % 2]），让模型在同一状态下
# 只能靠“有没有骂人”来区分要不要设边界。v6 的探测显示，纠错回复变长后，模型在 withdrawn
# 状态下把纠错和边骂边提要求混在一起（48 次里 17 次设边界，v5 是 0 次）。


def jitter_state(kind, rng):
    """取一类状态并加一点扰动，扰动后选出的模式必须不变。

    :param kind: STATES 的键
    :param rng: random.Random
    :returns: (EmotionState, Policy)
    """
    base, mode = STATES[kind]
    for _ in range(50):
        kw = {k: v + rng.uniform(-0.03, 0.03) for k, v in base.items()}
        st = EmotionState(**kw)
        pol = choose_policy(st)
        if pol.mode == mode:
            return st, pol
    raise ValueError(f"状态 {kind} 扰动后选不出模式 {mode}")


def build_messages(state, policy, use_state, user, history=()):
    """用 Agent 的拼法得到这一轮发给模型的消息。

    :param state: EmotionState
    :param policy: Policy（关状态时用 Policy()）
    :param use_state: 是否把状态描述和行为要求放进提示词
    :param user: 对方这句话
    :param history: [(对方的话, 我的回复), ...]，放在这句之前
    :returns: 消息列表
    """
    with tempfile.TemporaryDirectory() as tmp:
        ag = Agent(None, os.path.join(tmp, "a"), use_state=use_state, use_memory=False, use_self=True)
        ag.state = state
        system = ag._build_system(user, policy)
    msgs = [{"role": "system", "content": system}]
    for u, a in history:
        msgs += [{"role": "user", "content": u}, {"role": "assistant", "content": a}]
    msgs.append({"role": "user", "content": user})
    return msgs


def build_examples(source, distill, seed=0):
    """组装全部样本。

    :param source: data_source.json 的内容
    :param distill: 函数 distill(messages, policy) → 基座模型生成的回复
    :param seed: 状态扰动的随机种子
    :returns: 样本列表，每项含 messages、reply、source、use_state、mode
    """
    rng = random.Random(seed)
    out = []
    hand = []
    for cat, items in source["hand"].items():
        for i, ex in enumerate(items):
            if cat == "apology_hurt":
                kind = APOLOGY_KINDS[i % 3]
            elif cat in ("insult_request", "correction_twin"):
                kind = INSULT_REQUEST_KINDS[i % 2]
            elif cat == "correction":
                kind = CORRECTION_KINDS[i % 3]
            else:
                kind = cat
            hand.append((cat, kind, ex))
    for cat, kind, ex in hand:
        st, pol = jitter_state(kind, rng)
        msgs = build_messages(st, pol, True, ex["user"], ex.get("history", ()))
        out.append({"messages": msgs, "reply": ex["reply"], "source": f"hand:{cat}",
                    "use_state": True, "mode": pol.mode})
    for cat, kind, ex in hand:
        st, _ = jitter_state(kind, rng)
        msgs = build_messages(st, Policy(), False, ex["user"], ex.get("history", ()))
        out.append({"messages": msgs, "reply": distill(msgs, Policy()), "source": f"contrast:{cat}",
                    "use_state": False, "mode": "neutral"})
    for ex in source["normal"]:
        st, pol = jitter_state(ex["kind"], rng)
        for use_state in (True, False):
            p = pol if use_state else Policy()
            msgs = build_messages(st, p, use_state, ex["user"], ex.get("history", ()))
            out.append({"messages": msgs, "reply": distill(msgs, p), "source": f"normal:{ex['kind']}",
                        "use_state": use_state, "mode": p.mode})
    return out


def main():
    """命令行入口：加载基座模型生成对照和日常样本的回复，写出 train.jsonl。"""
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", default=os.path.join(HERE, "data_source.json"))
    ap.add_argument("--out", default=os.path.join(HERE, "train.jsonl"))
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    import torch
    from dawn.llm import LocalLLM
    llm = LocalLLM()
    counter = [0]

    def distill(msgs, policy):
        torch.manual_seed(args.seed * 100000 + counter[0])
        counter[0] += 1
        return llm.generate(msgs, max_new_tokens=policy.max_new_tokens, temperature=policy.temperature)

    with open(args.source, encoding="utf-8") as f:
        source = json.load(f)
    examples = build_examples(source, distill, args.seed)
    with open(args.out, "w", encoding="utf-8") as f:
        for ex in examples:
            f.write(json.dumps(ex, ensure_ascii=False) + "\n")
    by = {}
    for ex in examples:
        key = ex["source"].split(":")[0]
        by[key] = by.get(key, 0) + 1
    print("样本数", len(examples), by, "→", args.out)


if __name__ == "__main__":
    main()
