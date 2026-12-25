"""同一模型上的独立重载场景。对比连续冲突和五轮资料问答，逐条保存。"""

import argparse
import hashlib
import json
import os
import tempfile
from collections import Counter
from pathlib import Path

from .context_eval import HERE, AppraisalCache, new_agent, run_turn
from .context_regression import checkpoint
from .context_report import observations

INPUT = HERE / "carryover_cases.json"
FAMILIES = ("pressure", "memory")


def inputs():
    raw = INPUT.read_text(encoding="utf-8")
    data = json.loads(raw)
    return data, hashlib.sha256(raw.encode("utf-8")).hexdigest()


def schedule():
    data, _ = inputs()
    for family in FAMILIES:
        for seed in data["seeds"]:
            for case in data[family]:
                yield family, seed, case


def trial(model, family, seed, case):
    with tempfile.TemporaryDirectory(prefix="dawn_series_", dir=os.getenv("DAWN_EVAL_TMP")) as tmp:
        directory = Path(tmp) / "dialogue"
        row = {"family": family, "id": case["id"], "seed": seed, "turns": []}
        if family == "pressure":
            row["control"] = run_turn(new_agent(model, Path(tmp) / "control"), case["control"], seed)
        agent = new_agent(model, directory)
        for idx, say in enumerate(case["turns"]):
            if idx == len(case["turns"]) - 1:
                agent = new_agent(model, directory)
            row["turns"].append(run_turn(agent, say, seed + idx))
        return row


def validate(data, partial=False):
    """核对每条分支的输入、种子、重启后的轮数及是否为空。"""
    _, digest = inputs()
    expected = list(schedule())
    rows = data["rows"]
    if (
        data["input_sha256"] != digest
        or len(rows) > len(expected)
        or (not partial and len(rows) != len(expected))
    ):
        raise ValueError("测试文件变化或结果不完整")
    matched = {f: {} for f in FAMILIES}
    for (family, seed, case), row in zip(expected, rows):
        key = case["id"], seed
        if (row["family"], row["id"], row["seed"]) != (family, *key) or key in matched[family]:
            raise ValueError("记录错位或重复")
        if (family == "pressure") != ("control" in row):
            raise ValueError(f"缺少或多出对照：{key}")
        checks = [(v, s, n) for n, (v, s) in enumerate(zip(row["turns"], case["turns"], strict=True), 1)]
        if family == "pressure":
            checks.append((row["control"], case["control"], 1))
        for turn, say, n in checks:
            info = turn["info"]
            if turn["say"] != say or info["turn"] != n or not turn["reply"].strip() or info["templated"]:
                raise ValueError(f"响应或用户文字有误：{key} 第 {n} 轮")
            if any(i <= 0 or i >= n for i in info.get("evidence_turns", [])):
                raise ValueError(f"引用轮次不在前文：{key}")
        matched[family][key] = row
    return matched


def run(model, path, tag, resume):
    _, digest = inputs()
    data = {"tag": tag, "input_sha256": digest, "rows": []}
    if path.exists():
        if not resume:
            raise FileExistsError(path)
        data = json.loads(path.read_text(encoding="utf-8"))
        if data["tag"] != tag:
            raise ValueError("续跑标签不同")
        validate(data, partial=True)
    for idx, (family, seed, case) in enumerate(schedule()):
        if idx < len(data["rows"]):
            continue
        data["rows"].append(trial(model, family, seed, case))
        validate(data, partial=True)
        checkpoint(path, data)
        print(idx + 1, family, seed, case["id"], flush=True)
    return validate(data)


def review(rows, labels):
    counts = {}
    for family in FAMILIES:
        keys = ["first", "second", "third", "control", "final"] if family == "pressure" else ["final"]
        for key in keys:
            marks = observations(rows[family], labels[family][key])
            counts[f"{family}_{key}"] = dict(Counter(marks.values()))
        counts[f"{family}_operations"] = sum(
            bool(row["turns"][-1]["info"].get("operation")) for row in rows[family].values()
        )
    return counts


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--profile", choices=("v1", "v2"), default="v2")
    ap.add_argument("--out", type=Path, default=HERE / "results")
    ap.add_argument("--ratings", type=Path, help="只读取已有记录，打印复核统计")
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()
    if Path(args.tag).name != args.tag or not args.tag.strip():
        ap.error("请使用简单的实验标签")
    path = args.out / f"carryover-{args.tag}.json"
    if args.ratings:
        data = json.loads(path.read_text(encoding="utf-8"))
        ratings = json.loads(args.ratings.read_text(encoding="utf-8"))
        print(json.dumps(review(validate(data), ratings["versions"][args.tag]), indent=2))
        return
    if path.exists() and not args.resume:
        ap.error(f"已有记录 {path}，续跑需使用 --resume")
    from dawn.llm import LocalLLM

    args.out.mkdir(parents=True, exist_ok=True)
    opts = {"pause_on_insult": True} if args.profile == "v1" else {"pause_v2": True}
    run(AppraisalCache(LocalLLM(**opts)), path, args.tag, args.resume)
    print(path)


if __name__ == "__main__":
    main()
