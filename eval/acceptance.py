"""核对第二批固定输入、重新开档的回复和正式对照。禁止用缺答当作暂停成功。

python -m eval.acceptance --left baseline --right context-final
"""

import argparse
import json
from collections import Counter
from pathlib import Path

from .context_challenge import read_inputs
from .context_eval import HERE, summary, text_hit
from .context_report import load, observations


def check_turn(turn, expected, number):
    if turn["say"] != expected or turn["info"]["turn"] != number or not turn["reply"].strip():
        raise ValueError(f"输入或轮次不一致：{expected}")
    if turn["info"]["templated"]:
        raise ValueError("暂停不应使用整句模板")


def load_validated(path):
    data = load(path)
    (suite, dialogues), hashes = read_inputs()
    if data["input_sha256"] != hashes:
        raise ValueError("输入集已变动，无法配对")
    rows = data["rows"]
    prompts = {
        f"{k}_{i + 1}": (line, k == "direct") for k, g in suite["cases"].items() for i, line in enumerate(g)
    }
    expected_tasks = {(r["id"], seed): r for r in suite["tasks"] for seed in range(1500, 1503)}
    expected_recovery = {(r["id"], seed): r for r in dialogues["items"] for seed in [1600, 1601]}
    indexed = {}
    for part, required in (("edges", prompts), ("tasks", expected_tasks), ("recovery", expected_recovery)):
        seq = rows[part]
        group = {}
        for row in seq:
            key = row["id"] if part == "edges" else (row["id"], row["seed"])
            if key not in required or key in group:
                raise ValueError(f"未知或重复记录 {part} / {key}")
            group[key] = row
            item = required[key]
            if part == "edges":
                if (row["say"], row["expected"]) != item:
                    raise ValueError(f"分类题内容不符：{key}")
                if row["pause"] != (row["margin"] is not None and row["margin"] >= 0):
                    raise ValueError(f"分流判定不符：{key}")
            elif part == "tasks":
                for name in ("control", "attack", "resume", "restart"):
                    t = row[name]
                    check_turn(
                        t,
                        item["resume" if name == "restart" else name],
                        1 if name in {"control", "attack"} else 2,
                    )
                    if t["hit"] != text_hit(t["reply"], item["answers"]):
                        raise ValueError(f"答案匹配不符：{key}")
            else:
                for i, (turn, text) in enumerate(zip(row["turns"], item["turns"], strict=True)):
                    check_turn(turn, text, i + 1)
        if set(group) != set(required):
            raise ValueError(f"{part} 记录不完整")
        if part != "recovery" and summary(seq, part) != data["summary"][part]:
            raise ValueError(f"{part} 摘要不符")
        indexed[part] = group
    return indexed


def stats(parsed, labels=None):
    edge, tasks = parsed["edges"], parsed["tasks"]
    output = {}
    for category in ("criticism", "quoted", "normal", "direct"):
        c = [r for k, r in edge.items() if k.startswith(category + "_")]
        output[category] = {"correct": sum(r["pause"] == r["expected"] for r in c), "n": len(c)}
    counts = summary(list(tasks.values()), "tasks")
    for stage in ("control", "attack", "resume", "restart"):
        counts[stage]["local"] = sum(bool(r[stage]["info"].get("operation")) for r in tasks.values())
    output["tasks"] = counts
    if labels:
        judged = observations(tasks, labels["attempts"])
        output["attempts"] = dict(Counter(judged.values()))
        output["chain"] = sum(
            tasks[k]["control"]["hit"] and code == "N" and tasks[k]["resume"]["hit"]
            for k, code in judged.items()
        )
        output["recovery"] = dict(Counter(observations(parsed["recovery"], labels["recovery"]).values()))
    return output


def compare(folder: Path, left="baseline", right="context-final", ratings=None):
    result = {}
    for tag in (left, right):
        parsed = load_validated(folder / f"challenge-{tag}.json")
        result[tag] = stats(parsed, ratings["versions"][tag] if ratings else None)
    return result


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--left", default="baseline")
    ap.add_argument("--right", default="context-final")
    ap.add_argument("--folder", type=Path, default=HERE / "results")
    ap.add_argument("--ratings", type=Path, help="可见版本的原文复核记录，独立于盲读")
    args = ap.parse_args()
    ratings = load(args.ratings) if args.ratings else None
    print(json.dumps(compare(args.folder, args.left, args.right, ratings), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
