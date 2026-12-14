"""评测结果汇总：每个配置、每类场景的通过率，以及 full 与各消融配置的配对差异。

统计方式要点：
- 一个“试次”是同一个 (场景, 重复) 下的一次完整运行，通过率 = 该试次通过的检查数 / 检查总数。
- 同类场景（family）、tuned / heldout 分开汇总，避免把“阈值是看过输出后设的”场景和新场景混在一起。
- 配对比较：对每个 (场景, 重复)，用 full 的通过率减去某消融配置的通过率，对这些差取均值，
  并给出自助法（bootstrap）95% 置信区间。区间不含 0 才说明差异不太可能只是噪声。
- 试次数很少时区间会很宽，这是诚实的结果，不要硬解读。
"""
import math
import random
from collections import defaultdict


def trial_rate(res):
    """一次运行的检查通过率。"""
    checks = res["checks"]
    return sum(c["pass"] for c in checks) / len(checks)


def mean(xs):
    """均值；空列表返回 nan。"""
    return sum(xs) / len(xs) if xs else float("nan")


def stdev(xs):
    """样本标准差；少于 2 个数返回 nan。"""
    if len(xs) < 2:
        return float("nan")
    m = mean(xs)
    return math.sqrt(sum((x - m) ** 2 for x in xs) / (len(xs) - 1))


def bootstrap_ci(diffs, n_boot=4000, alpha=0.05, seed=0):
    """对一组差值求均值的自助法置信区间。

    :param diffs: 差值列表
    :param n_boot: 重采样次数
    :param alpha: 显著性水平；0.05 对应 95% 区间
    :param seed: 随机种子（让汇总本身可复现）
    :returns: (下界, 上界)；少于 2 个差值返回 (nan, nan)
    """
    if len(diffs) < 2:
        return float("nan"), float("nan")
    rng = random.Random(seed)
    n = len(diffs)
    means = sorted(mean([diffs[rng.randrange(n)] for _ in range(n)]) for _ in range(n_boot))
    return means[int(n_boot * alpha / 2)], means[int(n_boot * (1 - alpha / 2)) - 1]


def summarize(results):
    """汇总评测结果。

    :param results: {配置名: [run_scenario 返回的字典, ...]}
    :returns: 字典，含 by_config（每配置总体和分 split / family 的通过率）和 paired（配对差异）
    """
    by_config = {}
    for name, runs in results.items():
        groups = defaultdict(list)
        for r in runs:
            rate = trial_rate(r)
            groups["all"].append(rate)
            groups["split:" + r.get("split", "tuned")].append(rate)
            groups["family:" + r.get("family", r["id"])].append(rate)
        by_config[name] = {k: {"n": len(v), "mean": mean(v), "sd": stdev(v)} for k, v in groups.items()}

    paired = {}
    if "full" in results:
        full = {(r["id"], r.get("repeat", 0)): trial_rate(r) for r in results["full"]}
        for name, runs in results.items():
            if name == "full":
                continue
            diffs = {"all": [], "split:tuned": [], "split:heldout": []}
            fam = defaultdict(list)
            for r in runs:
                key = (r["id"], r.get("repeat", 0))
                if key not in full:
                    continue
                d = full[key] - trial_rate(r)
                diffs["all"].append(d)
                diffs["split:" + r.get("split", "tuned")].append(d)
                fam["family:" + r.get("family", r["id"])].append(d)
            diffs.update(fam)
            paired[name] = {k: {"n": len(v), "mean": mean(v), "ci": bootstrap_ci(v)}
                            for k, v in diffs.items() if v}
    return {"by_config": by_config, "paired": paired}


def _pct(x):
    """百分数字符串；nan 显示为 —。"""
    return "—" if x != x else f"{100 * x:.0f}%"


def format_summary(s):
    """把 summarize 的结果排成可读文本。"""
    lines = []
    keys = ["all", "split:tuned", "split:heldout",
            "family:hostile_then_recover", "family:fact_recall", "family:stable_preference"]
    lines.append("各配置的检查通过率（均值 ± 标准差，括号内是试次数）：")
    head = f"{'配置':10}" + "".join(f"{k:>28}" for k in keys)
    lines.append(head)
    for name, g in s["by_config"].items():
        row = f"{name:10}"
        for k in keys:
            if k in g:
                v = g[k]
                sd = "" if v["sd"] != v["sd"] else f"±{100 * v['sd']:.0f}"
                row += f"{_pct(v['mean']) + sd + ' (' + str(v['n']) + ')':>28}"
            else:
                row += f"{'—':>28}"
        lines.append(row)
    if s["paired"]:
        lines.append("\n配对差异：full 的通过率 − 该配置的通过率（正数表示全开更好；区间是 95% 自助法）：")
        for name, g in s["paired"].items():
            lines.append(f"  对 {name}：")
            for k in keys:
                if k in g:
                    v = g[k]
                    lo, hi = v["ci"]
                    ci = "区间不可算" if lo != lo else f"[{100 * lo:+.0f}%, {100 * hi:+.0f}%]"
                    sig = "" if lo != lo else ("  ← 区间不含 0" if (lo > 0 or hi < 0) else "")
                    lines.append(f"    {k:30} 均值 {100 * v['mean']:+.0f}%  {ci}  n={v['n']}{sig}")
    return "\n".join(lines)


def main():
    """命令行：python -m eval.summarize <结果文件.json>，对已有结果重新汇总。"""
    import argparse
    import json
    import sys
    sys.stdout.reconfigure(errors="replace")
    ap = argparse.ArgumentParser()
    ap.add_argument("path")
    args = ap.parse_args()
    with open(args.path, encoding="utf-8") as f:
        data = json.load(f)
    print(format_summary(summarize(data["results"])))


if __name__ == "__main__":
    main()
