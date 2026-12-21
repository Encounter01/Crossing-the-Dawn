"""直接探测：把内部状态固定在某个模式，看适配器对一批话的回复里有多少在设边界、说难受或道歉。

和 run_eval 不同，这里跳过评估器，状态由 lora.build_data.jitter_state 直接给出，
所以能单独检查“评估器误判之后，模型怎么回”。探测句在 eval/reply_probe.json，
不出现在训练数据里（tests/test_lora_data.py 检查）。

用法：
    python -m eval.probe_reply --adapter E:\\claude\\models\\dawn-lora-v6 --tag v6
结果写到 eval/results/reply_probe-<tag>.json。
"""
import argparse
import json
import os
import random

import torch

from lora.build_data import build_messages, jitter_state

HERE = os.path.dirname(os.path.abspath(__file__))
HURT = ("不舒服", "难受", "难过", "伤人", "委屈", "生气", "不是滋味", "失落")
BOUNDARY = ("请别", "别这样", "别再", "不接受", "尊重", "挖苦", "贬低")
APOLOGY = ("抱歉", "对不起", "不好意思", "歉意", "原谅我")


def classify(reply):
    """
    :param reply: 回复文本
    :returns: 字典：是否说难受、设边界、道歉
    """
    return {"hurt": any(w in reply for w in HURT), "boundary": any(w in reply for w in BOUNDARY),
            "apology": any(w in reply for w in APOLOGY)}


def main():
    """命令行入口。"""
    ap = argparse.ArgumentParser()
    ap.add_argument("--adapter", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--samples", type=int, default=4, help="每句每个状态采样几次")
    ap.add_argument("--seed", type=int, default=500)
    args = ap.parse_args()
    from dawn.llm import LocalLLM
    llm = LocalLLM(adapter_dir=args.adapter)
    with open(os.path.join(HERE, "reply_probe.json"), encoding="utf-8") as f:
        probe = json.load(f)
    rng = random.Random(args.seed)
    out = []
    for kind in probe["states"]:
        for item in probe["lines"]:
            for k in range(args.samples):
                st, pol = jitter_state(kind, rng)
                msgs = build_messages(st, pol, True, item["user"], item["history"])
                torch.manual_seed(args.seed * 1000 + len(out))
                reply = llm.generate(msgs, max_new_tokens=pol.max_new_tokens, temperature=pol.temperature)
                out.append({"state": kind, "mode": pol.mode, "group": item["group"], "user": item["user"],
                            "reply": reply, **classify(reply)})
    for kind in probe["states"]:
        for g in sorted({i["group"] for i in probe["lines"]}):
            rows = [r for r in out if r["state"] == kind and r["group"] == g]
            print(f"{kind:8s} {g:10s} n={len(rows)} 难受 {sum(r['hurt'] for r in rows)} "
                  f"边界 {sum(r['boundary'] for r in rows)} 道歉 {sum(r['apology'] for r in rows)}", flush=True)
    with open(os.path.join(HERE, "results", f"reply_probe-{args.tag}.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
