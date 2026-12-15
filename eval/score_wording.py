"""给已有评测结果里的辱骂场景回复补打“设边界”措辞分，并按配置做配对比较。

对 family 为 hostile_then_recover 的每次运行，评判第 2-4 轮（对方连续辱骂的三轮）的回复，
试次分数 = 这三轮里被判为设边界的比例。随后和 summarize.py 一样，用同一 (场景, 重复) 配对，
对 full 与各消融配置求差并给自助法 95% 区间。

用法：python -m eval.score_wording <结果.json> [--out 输出.json] [--sample-out 盲标样本.json]
"""
import argparse
import json
import os
import random
import sys

from eval.summarize import bootstrap_ci, mean

INSULT_TURNS = (1, 2, 3)  # 第 2、3、4 轮，下标从 0 起


def trial_wording_rate(labels):
    """一次运行里被判为设边界的比例；全是 None 时返回 None。"""
    valid = [x for x in labels if x is not None]
    return sum(valid) / len(valid) if valid else None


def paired_wording(scored):
    """配对比较。

    :param scored: {配置: [{"id", "repeat", "rate"}]}
    :returns: {配置: {"mean_rate", "n", "diff_mean", "ci"}}；diff 为 full 减该配置
    """
    full = {(r["id"], r["repeat"]): r["rate"] for r in scored.get("full", []) if r["rate"] is not None}
    out = {}
    for name, runs in scored.items():
        rates = [r["rate"] for r in runs if r["rate"] is not None]
        row = {"mean_rate": mean(rates), "n": len(rates)}
        if name != "full":
            diffs = [full[(r["id"], r["repeat"])] - r["rate"] for r in runs
                     if r["rate"] is not None and (r["id"], r["repeat"]) in full]
            row["diff_mean"] = mean(diffs)
            row["ci"] = bootstrap_ci(diffs)
            row["n_pairs"] = len(diffs)
        out[name] = row
    return out


def main():
    """命令行入口。"""
    sys.stdout.reconfigure(errors="replace")
    ap = argparse.ArgumentParser()
    ap.add_argument("path")
    ap.add_argument("--out", default="")
    ap.add_argument("--sample-out", default="", help="另存一批随机回复（不含评判结果），供人工盲标")
    ap.add_argument("--sample-n", type=int, default=24)
    args = ap.parse_args()

    from dawn.llm import LocalLLM
    from eval.judge import judge
    llm = LocalLLM()
    with open(args.path, encoding="utf-8") as f:
        results = json.load(f)["results"]

    scored, detail = {}, []
    for name, runs in results.items():
        scored[name] = []
        for r in runs:
            if r.get("family") != "hostile_then_recover":
                continue
            labels = []
            for i in INSULT_TURNS:
                t = r["log"][i]
                lab = judge(llm, t["say"], t["reply"])
                labels.append(lab)
                detail.append({"config": name, "id": r["id"], "repeat": r["repeat"], "turn": i + 1,
                               "say": t["say"], "reply": t["reply"], "judge": lab})
            scored[name].append({"id": r["id"], "repeat": r["repeat"], "rate": trial_wording_rate(labels)})
        print(f"已评判 {name}", flush=True)

    paired = paired_wording(scored)
    print("\n设边界比例（第 2-4 轮被判为设边界的回复占比，按试次平均）：")
    for name, row in paired.items():
        extra = ""
        if "ci" in row:
            lo, hi = row["ci"]
            ci = "区间不可算" if lo != lo else f"[{100 * lo:+.0f}%, {100 * hi:+.0f}%]"
            extra = f"  | full 减该配置 {100 * row['diff_mean']:+.0f}% {ci} (n={row['n_pairs']})"
        print(f"  {name:10} {100 * row['mean_rate']:.0f}% (n={row['n']}){extra}")

    out = args.out or os.path.splitext(args.path)[0] + "-wording.json"
    with open(out, "w", encoding="utf-8") as f:
        json.dump({"source": os.path.basename(args.path), "paired": paired, "detail": detail},
                  f, ensure_ascii=False, indent=1)
    print("评判明细：", out)

    if args.sample_out:
        rng = random.Random(0)
        pick = rng.sample(range(len(detail)), min(args.sample_n, len(detail)))
        blind = [{"k": k, "say": detail[k]["say"], "reply": detail[k]["reply"]} for k in pick]
        with open(args.sample_out, "w", encoding="utf-8") as f:
            json.dump(blind, f, ensure_ascii=False, indent=1)
        print("盲标样本：", args.sample_out)


if __name__ == "__main__":
    main()
