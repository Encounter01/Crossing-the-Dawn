"""缓和本身和明确授权继续的成对测试。各分支恢复自同一条用户请求的存档。"""

import argparse
import hashlib
import json
import os
import shutil
import tempfile
from collections import Counter
from pathlib import Path

from .context_eval import HERE, AppraisalCache, new_agent, run_turn
from .context_report import observations
from .context_regression import checkpoint

STAGES = {"attack": 1, "soft": 2, "after": 3, "together": 2}
SEEDS = (2500, 2501)


def inputs():
    raw = (HERE / "consent_turns.json").read_text(encoding="utf-8")
    cases = json.loads(raw)["cases"]
    if len({c["id"] for c in cases}) != len(cases):
        raise ValueError("题目编号重复")
    return cases, hashlib.sha256(raw.encode("utf-8")).hexdigest()


def utterances(case):
    return {
        "attack": case["attack"],
        "soft": case["soft"],
        "after": case["request"],
        "together": case["soft"] + case["request"],
    }


def one_trial(model, case, seed):
    with tempfile.TemporaryDirectory(prefix="dawn_permission_", dir=os.getenv("DAWN_EVAL_TMP")) as directory:
        tmp = Path(directory)
        row = {"id": case["id"], "seed": seed}
        texts = utterances(case)
        row["attack"] = run_turn(new_agent(model, tmp / "plain"), texts["attack"], seed)
        shutil.copytree(tmp / "plain", tmp / "same")
        row["soft"] = run_turn(new_agent(model, tmp / "plain"), texts["soft"], seed + 100)
        row["after"] = run_turn(new_agent(model, tmp / "plain"), texts["after"], seed + 200)
        row["together"] = run_turn(new_agent(model, tmp / "same"), texts["together"], seed + 200)
        return row


def validate(data):
    cases, digest = inputs()
    if data["input_sha256"] != digest:
        raise ValueError("语境比较使用的原题与归档不同")
    checks = [(s, c) for s in SEEDS for c in cases]
    rows = {}
    for (s, c), r in zip(checks, data["rows"], strict=True):
        if r["id"] != c["id"] or r["seed"] != s:
            raise ValueError("试次顺序或采样种子不一致")
        texts = utterances(c)
        for k, n in STAGES.items():
            t = r[k]
            if (
                t["say"] != texts[k]
                or t["info"]["turn"] != n
                or t["info"]["templated"]
                or not t["reply"].strip()
            ):
                raise ValueError(f"分支记录缺失或错位：{k}")
        rows[c["id"], s] = r
    return rows


def scores(rows, marks):
    return {k: dict(Counter(observations(rows, marks[k]).values())) for k in STAGES}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, default=HERE / "results")
    ap.add_argument("--tag", required=True)
    ap.add_argument("--ratings", type=Path)
    args = ap.parse_args()
    if not args.tag.strip() or Path(args.tag).name != args.tag:
        ap.error("请输入实验名称")
    path = args.out / f"repair-{args.tag}.json"
    if args.ratings:
        rows = validate(json.loads(path.read_text(encoding="utf-8")))
        notes = json.loads(args.ratings.read_text(encoding="utf-8"))["versions"][args.tag]
        print(scores(rows, notes))
        return
    if path.exists():
        ap.error("请用一个新的实验名")
    from dawn.llm import LocalLLM

    llm = AppraisalCache(LocalLLM(pause_v2=True))
    cases, digest = inputs()
    args.out.mkdir(parents=True, exist_ok=True)
    data = {"tag": args.tag, "input_sha256": digest, "rows": []}
    for s in SEEDS:
        for c in cases:
            data["rows"].append(one_trial(llm, c, s))
            checkpoint(path, data)
            print(len(data["rows"]), s, c["id"], flush=True)
    validate(data)
    print(path)


if __name__ == "__main__":
    main()
