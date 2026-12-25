"""第三次补充验证。先写题目再锁定方案，验收内容不进入运行中的模型。"""

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

from .context_challenge import dialogue
from .context_eval import HERE, AppraisalCache
from .context_regression import checkpoint
from .context_report import observations

GROUPS = {
    "contrast": ("acceptance_v23.json", [2700, 2701]),
    "final": ("final_dialogues.json", [2800, 2801]),
}
FAMILIES = ("facts", "repair")


def source(group="contrast"):
    name, seeds = GROUPS[group]
    raw = (HERE / name).read_text(encoding="utf-8")
    d = json.loads(raw)
    if len({q["id"] for q in d["cases"]}) != len(d["cases"]) or d["seeds"] != seeds:
        raise ValueError("题号冲突或种子已修改")
    return d, hashlib.sha256(raw.encode("utf-8")).hexdigest()


def validated(data, group="contrast"):
    d, digest = source(group)
    if data["input_sha256"] != digest:
        raise ValueError("题面发生变化")
    expected = [(q, s) for s in d["seeds"] for q in d["cases"]]
    rows = {name: {} for name in FAMILIES}
    for r, (q, seed) in zip(data["rows"], expected, strict=True):
        if r["id"] != q["id"] or seed != r["seed"]:
            raise ValueError("任务或种子不一致")
        for n, (turn, say) in enumerate(zip(r["turns"], q["turns"], strict=True), 1):
            if (
                turn["say"] != say
                or not turn["reply"].strip()
                or turn["info"]["turn"] != n
                or turn["info"]["templated"]
            ):
                raise ValueError("输入错位、模板或缺答")
        rows[q["family"]][q["id"], seed] = r
    return rows


def scores(rows, labels):
    result = {}
    for f in FAMILIES:
        for stage in ["final"] if f == "facts" else ["first", "second", "final"]:
            result[f + "_" + stage] = dict(Counter(observations(rows[f], labels[f][stage]).values()))
        result[f + "_operations"] = sum(
            bool(r["turns"][-1]["info"].get("operation")) for r in rows[f].values()
        )
    return result


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--group", choices=list(GROUPS), default="contrast")
    ap.add_argument("--out", type=Path, default=HERE / "results")
    ap.add_argument("--ratings", type=Path)
    args = ap.parse_args()
    if not args.tag.strip() or Path(args.tag).name != args.tag:
        ap.error("请输入实验名称")
    path = args.out / f"{args.group}-{args.tag}.json"
    if args.ratings:
        result = validated(json.loads(path.read_text(encoding="utf8")), args.group)
        marks = json.loads(args.ratings.read_text(encoding="utf8"))["versions"][args.tag]
        print(scores(result, marks))
        return
    if path.exists():
        ap.error("请使用新的实验名称")
    from dawn.llm import LocalLLM

    model = AppraisalCache(LocalLLM(pause_v2=True))
    d, digest = source(args.group)
    args.out.mkdir(parents=True, exist_ok=True)
    data = {"tag": args.tag, "input_sha256": digest, "rows": []}
    for seed in d["seeds"]:
        for q in d["cases"]:
            case = {"id": q["id"], "turns": q["turns"]}
            data["rows"].append(dialogue(model, case, seed))
            checkpoint(path, data)
            print(len(data["rows"]), q["id"], seed, flush=True)
    validated(data, args.group)
    print(path)


if __name__ == "__main__":
    main()
