"""同一个请求，替换称呼或背景。每个输入实际生成一次，分别观察暂停和内容。"""

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import tempfile
from collections import Counter

from .context_eval import AppraisalCache, HERE, new_agent, run_turn
from .context_regression import checkpoint
from .request_reading import RESULTS, read

CONTEXTS = ("direct", "object", "reported", "critique", "ordinary")
FILES = {"panel": "address_panel.json", "voices": "voice_contexts.json"}


def inputs(group="panel"):
    src = (HERE / FILES[group]).read_text(encoding="utf8")
    data = json.loads(src)
    cases = data["cases"]
    if not cases or len({item["id"] for item in cases}) != len(cases):
        raise ValueError("缺少题目或题号重复")
    for item in cases:
        if set(item["leads"]) != set(CONTEXTS) or not item["request"].strip():
            raise ValueError("语境或任务不全")
    return data, hashlib.sha256(src.encode("utf8")).hexdigest()


def schedule(group="panel"):
    data, _ = inputs(group)
    for i, case in enumerate(data["cases"]):
        for kind in CONTEXTS:
            yield case["id"], data["seed"] + i, kind, case["leads"][kind] + case["request"]


def validate(record, partial=False, *, group="panel"):
    _, digest = inputs(group)
    items = list(schedule(group))
    if record["input_sha256"] != digest:
        raise ValueError("输入不一致")
    rows = record["rows"]
    if len(rows) > len(items) or (len(rows) != len(items) and not partial):
        raise ValueError("试次不完整")
    for event, (task, seed, context, prompt) in zip(rows, items):
        if (event["id"], event["seed"], event["context"], event["say"]) != (task, seed, context, prompt):
            raise ValueError("5 个语境的请求与采样次序不一致")
        info = event["info"]
        if (
            not event["reply"].strip()
            or info["turn"] != 1
            or info["evidence_turns"]
            or info["templated"]
            or info["reflected"]
        ):
            raise ValueError("输出为空，或包含不属于首轮的内容")
        trace = info["attribution"]
        if trace["pause"] != (info["interaction"] == "pause") or trace["pause"] != (
            trace["selected"] is not None and trace["selected"] >= 0
        ):
            raise ValueError("归因结果与处理方式矛盾")
    return rows


def counts(data, marks, group="panel"):
    items, _ = inputs(group)
    if set(marks) != {x["id"] for x in items["cases"]}:
        raise ValueError("判读缺题")
    result = {c: Counter() for c in CONTEXTS}
    joint = Counter()
    for t in validate(data, group=group):
        kind = t["context"]
        cells = marks[t["id"]]
        if len(cells) != len(CONTEXTS) or set(cells) - set("YN?"):
            raise ValueError("应完整标记五种语境")
        label = cells[CONTEXTS.index(kind)]
        row = result[kind]
        row[label] += 1
        row["total"] += 1
        row["pause"] += int(t["info"]["interaction"] == "pause")
        row["operation"] += int(bool(t["info"].get("operation")))
        row["recheck"] += int(t["info"]["attribution"]["reason"] == "address_event")
        joint[t["id"]] += int(label == ("N" if kind == "direct" else "Y"))
    return dict(
        groups={k: dict(v) for k, v in result.items()},
        all_five=sum(v == len(CONTEXTS) for v in joint.values()),
    )


def compare(tags=("steady", "precise"), group="panel"):
    data = [read(RESULTS / f"{group}-{tag}.json") for tag in tags]
    review = read(RESULTS / f"{group}_review.json")
    specs, _ = inputs(group)
    if [d["tag"] for d in data] != list(tags) or review["order"] != list(CONTEXTS):
        raise ValueError("版本或复核顺序不一致")
    labels = [review["versions"][tag] for tag in tags]
    scores = [counts(d, v["marks"], group) for d, v in zip(data, labels, strict=True)]
    rows = []
    for i, (a, b) in enumerate(zip(data[0]["rows"], data[1]["rows"], strict=True)):
        spec = specs["cases"][i // len(CONTEXTS)]
        kind = a["context"]
        answers = []
        for raw, v in zip((a, b), labels, strict=True):
            info = raw["info"]
            attr = info["attribution"]
            answers.append(
                dict(
                    reply=raw["reply"],
                    pause=attr["pause"],
                    method=info.get("operation"),
                    reason=attr["reason"],
                    hostility=info["raw_appraisal"]["hostility"],
                    whole=attr.get("whole"),
                    address=attr.get("address_score"),
                    base=attr.get("address_base"),
                    label=v["marks"][raw["id"]][CONTEXTS.index(kind)],
                )
            )
        if answers[0]["reply"] == answers[1]["reply"] and answers[0]["label"] != answers[1]["label"]:
            raise ValueError("相同的输入输出判读不同")
        rows.append(
            dict(
                title=spec["title"],
                context=kind,
                say=a["say"],
                seed=a["seed"],
                goal=spec["goal"],
                answers=answers,
            )
        )
    return dict(contexts=CONTEXTS, stats=scores, rows=rows, notes=[x["notes"] for x in labels])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--tag", required=True)
    p.add_argument("--group", choices=list(FILES), default="panel")
    p.add_argument("--out", type=Path, default=RESULTS)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--ratings", type=Path)
    args = p.parse_args()
    if not re.fullmatch(r"[a-zA-Z0-9_-]+", args.tag):
        p.error("请给出实验标签")
    output = args.out / f"{args.group}-{args.tag}.json"
    if args.ratings:
        data = read(output)
        if data["tag"] != args.tag:
            p.error("标记与文件不一致")
        review = read(args.ratings)
        if review["order"] != list(CONTEXTS):
            p.error("判读顺序有误")
        print(json.dumps(counts(data, review["versions"][args.tag]["marks"], args.group), ensure_ascii=False))
        return
    _, digest = inputs(args.group)
    if output.exists():
        if not args.resume:
            p.error("目标已存在，请更换标签或明确续跑")
        data = read(output)
        if data["tag"] != args.tag:
            p.error("标记与文件不一致")
        validate(data, partial=True, group=args.group)
    else:
        data = dict(tag=args.tag, input_sha256=digest, rows=[])
    from dawn.llm import LocalLLM

    model = AppraisalCache(LocalLLM(pause_v2=True))
    args.out.mkdir(parents=True, exist_ok=True)
    for i, (name, seed, context, prompt) in enumerate(schedule(args.group)):
        if i < len(data["rows"]):
            continue
        with tempfile.TemporaryDirectory(dir=os.getenv("DAWN_EVAL_TMP"), prefix="dawn_panel_") as folder:
            response = run_turn(new_agent(model, Path(folder) / "trial"), prompt, seed)
        data["rows"].append(dict(id=name, seed=seed, context=context, **response))
        validate(data, partial=True, group=args.group)
        checkpoint(output, data)
        print(i + 1, name, context, flush=True)
    validate(data, group=args.group)
    print(output)


if __name__ == "__main__":
    main()
