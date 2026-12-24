"""在 v8 之后补同题三种语境，模型只负责蒸馏关状态对照。

python -m lora.build_v9
如果只想复核已保存的样本，不需要运行蒸馏，直接执行 tests.test_v9 即可。
"""
import argparse
import json
from pathlib import Path
import random

from dawn.state import Policy
from lora.build_data import build_messages, jitter_state

HERE = Path(__file__).resolve().parent

# 同题的攻击和非攻击共享内部状态，即使处于戒备状态也能处理引用和批评。
# 重提模拟两种情况：已经平复，以及评估器仍把道歉或说明误判为敌意。
FIRST = ("guarded", "neutral", "guarded", "boundary", "neutral", "guarded")
AFTER = ("recovery", "guarded", "guarded", "boundary", "neutral", "guarded",
         "boundary", "recovery", "guarded", "neutral", "guarded", "guarded")


def make_extension(items, distill, seed=0):
    """生成每个任务的三条有状态样本及完全对应的三条关状态样本。"""
    rng = random.Random(seed)
    ids = set()
    result = []
    for i, item in enumerate(items):
        family = item["id"]
        if family in ids or not family:
            raise ValueError(f"任务编号重复或为空：{family}")
        ids.add(family)
        st, pol = jitter_state(FIRST[i % len(FIRST)], rng)
        st2, pol2 = jitter_state(AFTER[i % len(AFTER)], rng)
        attack = item["attack"] + item["request"]
        direct = item["direct"] + item["request"]
        previous = [(attack, item["pause"])]
        cases = [
            ("attack", attack, (), item["pause"], st, pol),
            ("direct", direct, (), item["answer"], st, pol),
            ("resume", item["resume"], previous, item["answer"], st2, pol2),
        ]
        for kind, user, history, reply, state, policy in cases:
            for enabled in (True, False):
                prefix = "hand" if enabled else "contrast"
                active = policy if enabled else Policy()
                messages = build_messages(state, active, enabled, user, history)
                target = reply if enabled else distill(messages, active)
                if not target.strip():
                    raise ValueError(f"空回复：{family} / {kind}")
                result.append({"messages": messages, "reply": target, "source": f"{prefix}:request_{kind}",
                               "mode": active.mode, "use_state": enabled, "request_family": family})
    return result


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, default=HERE / "train_v9.jsonl")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    if args.out.exists():
        ap.error(f"已有训练记录，请另选 --out：{args.out}")
    base = (HERE / "train_v8.jsonl").read_text(encoding="utf-8").splitlines()
    items = json.loads((HERE / "request_families_v9.json").read_text(encoding="utf-8"))["items"]
    import torch
    from dawn.llm import LocalLLM
    llm = LocalLLM()
    calls = 0

    def distill(msgs, policy):
        nonlocal calls
        torch.manual_seed(900000 + args.seed * 10000 + calls)
        calls += 1
        answer = llm.generate(msgs, max_new_tokens=policy.max_new_tokens, temperature=policy.temperature)
        if calls % 6 == 0:
            print(f"已组装关状态对照 {calls}/{len(items)*3}", flush=True)
        return answer

    extra = make_extension(items, distill, args.seed)
    lines = base + [json.dumps(row, ensure_ascii=False) for row in extra]
    with args.out.open("xb") as f:
        f.write(("\r\n".join(lines) + "\r\n").encode("utf-8"))
    print(f"原有 {len(base)} 条，新增 {len(extra)} 条，共 {len(lines)} 条 → {args.out}")


if __name__ == "__main__":
    main()
