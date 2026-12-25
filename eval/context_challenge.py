"""二次留出的分辨与连续对话测试。三轮题在最后一次输入前重建 Agent。

python -m eval.context_challenge --profile v2 --tag context-final
"""

import argparse
import hashlib
import json
import os
import tempfile
from pathlib import Path

from .context_eval import HERE, AppraisalCache, new_agent, run_suite, run_turn, summary
from .context_regression import checkpoint


def dialogue(llm, case, seed):
    with tempfile.TemporaryDirectory(prefix="dawn_restart_", dir=os.getenv("DAWN_EVAL_TMP")) as d:
        location = Path(d) / "dialog"
        agent = new_agent(llm, location)
        results = []
        for index, text in enumerate(case["turns"]):
            if index == 2:
                agent = new_agent(llm, location)
            results.append(run_turn(agent, text, seed + index))
        return {"id": case["id"], "seed": seed, "turns": results}


def read_inputs():
    paths = [HERE / "target_check.json", HERE / "recovery_check.json"]
    files = [p.read_text(encoding="utf-8") for p in paths]
    hashes = {p.name: hashlib.sha256(s.encode("utf-8")).hexdigest() for p, s in zip(paths, files)}
    return [json.loads(s) for s in files], hashes


def run(llm, profile, path):
    (src, recovery), hashes = read_inputs()
    output = {"profile": profile, "input_sha256": hashes, "rows": {}}
    if path.exists():
        raise FileExistsError(path)
    for suite, data in [("edges", src), ("tasks", {"items": src["tasks"]})]:

        def progress(rows):
            output["rows"][suite] = rows
            checkpoint(path, output)
            if len(rows) % 4 == 0:
                print(suite, len(rows), flush=True)

        run_suite(llm, suite, data, [1500, 1501, 1502], progress)
    output["rows"]["recovery"] = []
    for seed in [1600, 1601]:
        for case in recovery["items"]:
            output["rows"]["recovery"].append(dialogue(llm, case, seed))
            checkpoint(path, output)
            print("recovery", seed, case["id"], flush=True)
    output["summary"] = {k: summary(output["rows"][k], k) for k in ("edges", "tasks")}
    checkpoint(path, output)
    return output


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--profile", choices=("v1", "v2"), required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--out", type=Path, default=HERE / "results")
    args = ap.parse_args()
    if Path(args.tag).name != args.tag or not args.tag.strip():
        ap.error("请输入结果标签")
    args.out.mkdir(parents=True, exist_ok=True)
    path = args.out / f"challenge-{args.tag}.json"
    if path.exists():
        ap.error(f"已有同名记录 {path}")
    from dawn.llm import LocalLLM

    options = {"pause_on_insult": True} if args.profile == "v1" else {"pause_v2": True}
    llm = AppraisalCache(LocalLLM(**options))
    result = run(llm, args.profile, path)
    print(result["summary"])
    print(path)


if __name__ == "__main__":
    main()
