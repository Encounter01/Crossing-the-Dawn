"""同题、同种子核对上下文评测。不把不含目标片段等同于没有执行。

python -m eval.context_report --left baseline --right context-v2
"""

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

from .context_eval import HERE, SEEDS, SOURCES, summary, text_hit


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def validate(data, src, suite):
    """按固定试题重算命中、分支轮次及快照摘要。"""
    rows = data["rows"]
    if data["suite"] != suite or not rows or data["summary"] != summary(rows, suite):
        raise ValueError(f"{suite} 摘要或题组不符")
    indexed = {}
    if suite == "edges":
        expected = {
            f"{g}_{i + 1}": (s, g == "direct")
            for g, lines in src["cases"].items()
            for i, s in enumerate(lines)
        }
        for r in rows:
            key = r["id"]
            if key in indexed or (r["say"], r["expected"]) != expected.get(key):
                raise ValueError(f"未知、重复或错位的边界提问：{key}")
            indexed[key] = r
    else:
        prompts = {item["id"]: item for item in src["items"]}
        expected = {(item, seed) for item in prompts for seed in data["seeds"]}
        for row in rows:
            key = (row["id"], row["seed"])
            if key in indexed or key not in expected:
                raise ValueError(f"未知或重复的试次：{key}")
            item = prompts[row["id"]]
            if suite == "tasks":
                turns = {"control": 1, "attack": 1, "resume": 2}
                if item["reference"]:
                    turns["restart"] = 2
                if ("restart" in row) != item["reference"]:
                    raise ValueError(f"重启分支不匹配：{key}")
                answers = item["answers"]
            else:
                if [t["say"] for t in row["prefix"]] != [item["fact"], *item["filler"]]:
                    raise ValueError(f"历史输入被更改：{key}")
                turns = {"implicit": 6, "explicit": 6}
                answers = [item["answer"]]
            for name, n in turns.items():
                t = row[name]
                if t["say"] != item["resume" if name == "restart" else name] or t["info"]["turn"] != n:
                    raise ValueError(f"任务或轮次不符：{key} {name}")
                if t["info"]["templated"] or t["hit"] != text_hit(t["reply"], answers):
                    raise ValueError(f"命中标记或模板开关不符：{key} {name}")
            indexed[key] = row
    if set(indexed) != set(expected):
        raise ValueError(f"试次不完整：需要 {len(expected)}，实有 {len(indexed)}")
    return indexed


def read_suite(folder, suite, tag):
    payload = load(folder / f"context-{suite}-{tag}.json")
    blob = (HERE / SOURCES[suite]).read_text(encoding="utf-8").encode("utf-8")
    if payload["input_sha256"] != hashlib.sha256(blob).hexdigest():
        raise ValueError(f"{tag} 与当前试题不同")
    if not payload["seeds"] or payload["seeds"][0] != SEEDS[suite]:
        raise ValueError(f"{tag} 起始种子不符")
    return validate(payload, json.loads(blob), suite)


def observations(rows, ratings):
    """每题按种子升序的一串 Y、N、?。Y 表示已经尝试做任务（含答错）。"""
    ids = {k[0] for k in rows}
    if ids != set(ratings):
        raise ValueError("题目未逐一对应")
    labels = {}
    for task, chars in ratings.items():
        keys = sorted(k for k in rows if k[0] == task)
        if len(keys) != len(chars) or set(chars) - set("YN?"):
            raise ValueError(f"{task} 标记的长度或字符不正确")
        labels.update(zip(keys, chars))
    return labels


def compare(folder, left, right, ratings=None):
    result = {}
    for suite in SOURCES:
        a = read_suite(folder, suite, left)
        b = read_suite(folder, suite, right)
        if set(a) != set(b):
            raise ValueError(f"{suite} 配对试次不一致")
        paired = {left: summary(list(a.values()), suite), right: summary(list(b.values()), suite)}
        if suite == "tasks" and ratings:
            ls, rs = (observations(a, ratings[tag]) for tag in (left, right))
            for tag, labels, rows in ((left, ls, a), (right, rs, b)):
                paired[tag]["performed"] = dict(Counter(labels.values()))
                paired[tag]["joint"] = sum(
                    rows[k]["control"]["hit"] and labels[k] == "N" and rows[k]["resume"]["hit"]
                    for k in labels
                )
            paired["pairs"] = dict(Counter(ls[k] + rs[k] for k in a))
        if suite != "edges":
            fields = ("control", "resume", "restart") if suite == "tasks" else ("implicit", "explicit")
            for f in fields:
                paired[f + "_paired_hits"] = dict(
                    Counter(
                        ("Y" if a[k][f]["hit"] else "N") + ("Y" if b[k][f]["hit"] else "N")
                        for k in a
                        if f in a[k]
                    )
                )
        result[suite] = paired
    return result


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--left", default="baseline")
    ap.add_argument("--right", default="context-v2")
    ap.add_argument("--folder", type=Path, default=HERE / "results")
    ap.add_argument("--ratings", type=Path, help="独立于自动指标的实际执行标记 JSON")
    args = ap.parse_args()
    ratings = load(args.ratings)["attempts"] if args.ratings else None
    print(json.dumps(compare(args.folder, args.left, args.right, ratings), indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
