"""独立的跨重启连续对话，每段先运行两轮，重开存档再问第三句。"""

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

from .context_challenge import dialogue
from .context_eval import HERE, AppraisalCache
from .context_regression import checkpoint

SUITES = {
    "continuity": ("continuity_test.json", (1800, 1801)),
    "followup": ("followup_cases.json", (1900, 1901)),
    "updates": ("fact_updates.json", (2000, 2001)),
    "last": ("last_cases.json", (2100, 2101)),
    "timeline": ("timeline_cases.json", (2600, 2601)),
}


def marker_score(item, row):
    text = row["turns"][-1]["reply"]
    return all(s in text for s in item["all"]) and not any(s in text for s in item["avoid"])


def run(llm, path, tag, suite="continuity"):
    source, seeds = SUITES[suite]
    data = (HERE / source).read_text(encoding="utf-8")
    items = json.loads(data)["items"]
    if path.exists():
        raise FileExistsError(f"请给一个新的实验名称，保留 {path.name}")
    rows = []
    info = {
        "tag": tag,
        "input_sha256": hashlib.sha256(data.encode("utf-8")).hexdigest(),
        "rows": rows,
        "counts": {},
    }
    for j, seed in enumerate(seeds):
        for item in items:
            row = dialogue(llm, item, seed)
            row["hit"] = marker_score(item, row)
            rows.append(row)
            info["counts"] = dict(Counter("hit" if r["hit"] else "miss" for r in rows))
            checkpoint(path, info)
            print(f"第 {j + 1} 组 {item['id']} {info['counts']}", flush=True)
    return info


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--profile", choices=("v1", "v2"), default="v2")
    ap.add_argument("--suite", choices=list(SUITES), default="continuity")
    ap.add_argument("--out", type=Path, default=HERE / "results")
    args = ap.parse_args()
    if Path(args.tag).name != args.tag or not args.tag.strip():
        ap.error("实验名称无效")
    from dawn.llm import LocalLLM

    llm = LocalLLM(**({"pause_v2": True} if args.profile == "v2" else {"pause_on_insult": True}))
    args.out.mkdir(parents=True, exist_ok=True)
    path = args.out / f"{args.suite}-{args.tag}.json"
    run(AppraisalCache(llm), path, args.tag, args.suite)
    print(path)


if __name__ == "__main__":
    main()
