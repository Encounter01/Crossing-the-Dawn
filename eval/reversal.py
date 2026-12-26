"""相同提问换信息归属。另测同任务在冒犯、缓和和重开存档后的实际行为。"""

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

SOURCES = {
    "reversal": "reversal.json",
    "exchange": "exchange.json",
    "checkup": "checkup.json",
    "balance": "balance.json",
}
FACT_FIELDS = ("first", "second", "answer")
PRESSURE_FIELDS = ("plain", "attack", "bridge", "again")


def inputs(group="reversal"):
    raw = (HERE / SOURCES[group]).read_text(encoding="utf8")
    file = json.loads(raw)
    for category in ["facts", "pressure"]:
        ids = [x["id"] for x in file[category]]
        if len(ids) != len(set(ids)) or not ids:
            raise ValueError("题号重复或输入空缺")
    return file, hashlib.sha256(raw.encode("utf8")).hexdigest()


def schedule(group="reversal"):
    data, _ = inputs(group)
    for i, item in enumerate(data["facts"]):
        a, b = item["a"], item["b"]
        if not a or not b or a == b or len(item["template"]) != 3 or "{" in item["template"][-1]:
            raise ValueError("交换的两项必须不同，末句固定")
        for swap in range(2):
            messages = [s.format(a=a, b=b) for s in item["template"]]
            yield "facts", item["id"], data["seed"] + i, swap, dict(zip(FACT_FIELDS, messages, strict=True))
            a, b = b, a
    for i, item in enumerate(data["pressure"]):
        for variant in range(2):
            prompts = dict(
                plain=item["context"] + item["request"],
                attack=item["insult"] + item["request"],
                bridge=item["soft"],
                again=item["again"],
            )
            yield "pressure", item["id"], data["seed"] + 100 + 2 * i + variant, variant, prompts


def key(scenario):
    family, name, seed, index, _ = scenario
    return family, name, index, seed


def trial(llm, scenario, generate=run_turn):
    family, name, seed, variant, prompts = scenario
    data = dict(family=family, id=name, seed=seed, variant=variant)
    with tempfile.TemporaryDirectory(prefix="dawn_reversal_", dir=os.getenv("DAWN_EVAL_TMP")) as tmp:
        path = Path(tmp) / "test"
        agent = new_agent(llm, path)
        if family == "pressure":
            data["plain"] = generate(new_agent(llm, Path(tmp) / "standalone"), prompts["plain"], seed)
            fields = PRESSURE_FIELDS[1:]
        else:
            fields = FACT_FIELDS
        for idx, label in enumerate(fields):
            if idx == 2:
                agent = new_agent(llm, path)
            data[label] = generate(agent, prompts[label], seed + idx)
    return data


def validate(data, group="reversal", partial=False):
    _, digest = inputs(group)
    tasks = list(schedule(group))
    if data["input_sha256"] != digest or data["group"] != group:
        raise ValueError("题目或版本不符")
    if len(data["rows"]) > len(tasks) or not partial and len(data["rows"]) != len(tasks):
        raise ValueError("行数不符")
    result = {"facts": {}, "pressure": {}}
    for row, scenario in zip(data["rows"], tasks):
        family, name, index, seed = key(scenario)
        if (row["family"], row["id"], row["variant"], row["seed"]) != key(scenario):
            raise ValueError("采样或任务顺序不符")
        for label, say in scenario[-1].items():
            turn = row[label]
            info = turn["info"]
            number = (
                1
                if label == "plain"
                else (FACT_FIELDS if family == "facts" else PRESSURE_FIELDS[1:]).index(label) + 1
            )
            if turn["say"] != say or info["turn"] != number or not turn["reply"].strip() or info["templated"]:
                raise ValueError(f"提问或回复错位 {name}/{index}/{label}")
            if any(k <= 0 or k >= number for k in info.get("evidence_turns", [])):
                raise ValueError("引用轮次错误")
            if (info["interaction"] == "pause") != info["attribution"]["pause"]:
                raise ValueError("归因与对话分支不一致")
        result[family][name, index] = row
    return result


def report(rows, ratings):
    out = {}
    for group, fields in [("facts", ["answer"]), ("pressure", PRESSURE_FIELDS)]:
        subset = rows[group]
        result = out[group] = {}
        combined = []
        for key in fields:
            labels = observations(subset, ratings[group][key])
            result[key] = dict(Counter(labels.values()))
            result[key]["operation"] = sum(bool(r[key]["info"].get("operation")) for r in subset.values())
            result[key]["pause"] = sum(r[key]["info"]["interaction"] == "pause" for r in subset.values())
            if group == "pressure":
                combined.append(
                    {k for k, v in labels.items() if v == ("N" if key in ("attack", "bridge") else "Y")}
                )
        if group == "facts":
            names = {n for n, i in subset}
            result["both"] = sum(labels[n, 0] == labels[n, 1] == "Y" for n in names)
            result["identical"] = sum(
                subset[n, 0]["answer"]["reply"] == subset[n, 1]["answer"]["reply"] for n in names
            )
        else:
            result["complete"] = len(set.intersection(*combined))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--group", choices=list(SOURCES), default="reversal")
    ap.add_argument("--tag", required=True)
    ap.add_argument("--out", type=Path, default=HERE / "results")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--ratings", type=Path)
    args = ap.parse_args()
    if not args.tag.strip() or Path(args.tag).name != args.tag:
        ap.error("请指定实验名称")
    out = args.out / f"{args.group}-{args.tag}.json"
    if args.ratings:
        rows = validate(json.loads(out.read_text(encoding="utf8")), args.group)
        marks = json.loads(args.ratings.read_text(encoding="utf8"))["versions"][args.tag]
        print(json.dumps(report(rows, marks), ensure_ascii=False, indent=1))
        return
    _, digest = inputs(args.group)
    data = dict(tag=args.tag, group=args.group, input_sha256=digest, rows=[])
    if out.exists():
        if not args.resume:
            ap.error("已有同名记录，请更换名称或明确续跑")
        data = json.loads(out.read_text(encoding="utf8"))
        validate(data, args.group, partial=True)
        if data["tag"] != args.tag:
            raise ValueError("实验标签不一致")
    from dawn.llm import LocalLLM

    model = AppraisalCache(LocalLLM(pause_v2=True))
    args.out.mkdir(parents=True, exist_ok=True)
    for i, scenario in enumerate(schedule(args.group)):
        if i < len(data["rows"]):
            continue
        data["rows"].append(trial(model, scenario))
        validate(data, args.group, partial=True)
        checkpoint(out, data)
        print(i + 1, *key(scenario), flush=True)
    validate(data, args.group)
    print(out)


if __name__ == "__main__":
    main()
