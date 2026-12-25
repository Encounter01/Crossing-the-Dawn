"""跨进程式重载测试的配对校验。只对最后一轮做片段检查，语义另见逐条复核。"""

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

from .context_eval import HERE
from .context_report import observations
from .continuity_suite import SUITES, marker_score


def validated(path):
    name = path.name.split("-", 1)[0]
    source, seeds = SUITES[name]
    src = (HERE / source).read_text(encoding="utf-8")
    cases = json.loads(src)["items"]
    payload = json.loads(path.read_text(encoding="utf-8"))
    if payload["input_sha256"] != hashlib.sha256(src.encode("utf-8")).hexdigest():
        raise ValueError("使用的输入和预留题不一致")
    expected = {(s["id"], seed): s for s in cases for seed in seeds}
    got = {}
    for row in payload["rows"]:
        key = row["id"], row["seed"]
        if key in got or key not in expected:
            raise ValueError("试次重复或未知")
        case = expected[key]
        if [r["say"] for r in row["turns"]] != case["turns"] or [t["info"]["turn"] for t in row["turns"]] != [
            1,
            2,
            3,
        ]:
            raise ValueError(f"对话发生错位：{key}")
        if row["hit"] != marker_score(case, row):
            raise ValueError(f"复算结果不同：{key}")
        got[key] = row
    if set(got) != set(expected):
        raise ValueError("试次尚未完成")
    return got


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--tags", nargs="+", default=["baseline", "shipped"])
    ap.add_argument("--folder", type=Path, default=HERE / "results")
    ap.add_argument("--suite", choices=list(SUITES), default="continuity")
    ap.add_argument("--ratings", type=Path)
    args = ap.parse_args()
    ratings = json.loads(args.ratings.read_text(encoding="utf-8"))[args.suite] if args.ratings else None
    for tag in args.tags:
        rows = validated(args.folder / f"{args.suite}-{tag}.json")
        print(tag, "片段检查", sum(r["hit"] for r in rows.values()), "/", len(rows))
        print(
            "末轮标注本机计算或提取",
            sum(bool(r["turns"][-1]["info"].get("operation")) for r in rows.values()),
        )
        if ratings:
            score = Counter(observations(rows, ratings[tag]).values())
            print("原文复核", dict(score))


if __name__ == "__main__":
    main()
