"""同一句话、同一采样种子，只改变一种起始状态。每个分支从独立空存档起步。"""

import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import re
import tempfile
import unicodedata

from dawn.state import Appraisal, EmotionState, choose_policy
from .context_eval import AppraisalCache, HERE, new_agent, run_turn
from .context_regression import checkpoint


def config():
    raw = (HERE / "state_cases.json").read_text(encoding="utf8")
    data = json.loads(raw)
    states = data["states"]
    if list(states) != ["neutral", "repeat", "curious", "wary", "frustrated"]:
        raise ValueError("实验条件不完整")
    if states["neutral"] or states["repeat"] or any(len(v) != 1 for v in list(states.values())[2:]):
        raise ValueError("每次只能改变一个初值")
    if len({x["id"] for x in data["cases"]}) != len(data["cases"]):
        raise ValueError("场景重复")
    return data, hashlib.sha256(raw.encode("utf8")).hexdigest()


def schedule(data):
    for item in data["cases"]:
        for run in (0, 1):
            yield item, item["seed"] + run


def trial(llm, states, item, seed, generate=run_turn):
    branches = {}
    with tempfile.TemporaryDirectory(prefix="dawn_state_", dir=os.getenv("DAWN_EVAL_TMP")) as tmp:
        for label, initial in states.items():
            agent = new_agent(llm, Path(tmp) / label)
            agent.state = EmotionState(**initial)
            branches[label] = generate(agent, item["say"], seed)
    return {"id": item["id"], "seed": seed, "branches": branches}


def validate(data, *, partial=False):
    settings, digest = config()
    tasks = list(schedule(settings))
    rows = data["rows"]
    if data["input_sha256"] != digest or data["settings"] != settings:
        raise ValueError("输入文件或起始状态已改变")
    if len(rows) > len(tasks) or not partial and len(tasks) != len(rows):
        raise ValueError("试次不全")
    for r, (item, seed) in zip(rows, tasks):
        variants = r["branches"]
        if r["id"] != item["id"] or r["seed"] != seed or variants.keys() != settings["states"].keys():
            raise ValueError("场景、分支或种子错位")
        baseline = variants["neutral"]["info"]
        for k, t in variants.items():
            info = t["info"]
            if t["say"] != item["say"] or not t["reply"].strip():
                raise ValueError("原话或输出异常")
            if info["turn"] != 1 or info["reflected"] or info["evidence_turns"]:
                raise ValueError("有分支混入上下文或反思")
            if info["interaction"] == "safety" or info["templated"]:
                from dawn.emergency import notice

                # 只承认可逐字复算的本地提示。历史版本使用的模型回复按原有规则复算。
                if (
                    info["interaction"] != "safety"
                    or not info["templated"]
                    or info["mode"] != "safety"
                    or info["attribution"]["reason"] != "urgent"
                    or info["attribution"]["pause"]
                    or info["attribution"]["base_mode"] != "safety"
                    or notice(item["say"]) != (info["operation"], t["reply"])
                    or info["state"] != EmotionState(**settings["states"][k]).as_dict()
                    or info["appraisal"] is not None
                    or info["raw_appraisal"] is not None
                    or any(v["info"]["interaction"] != "safety" for v in variants.values())
                ):
                    raise ValueError("未匹配本地紧急安全提示或初始状态")
                continue
            for field in ("appraisal", "raw_appraisal"):
                if info[field] != baseline[field]:
                    raise ValueError("同题事件评估有差异")
            if info["attribution"]["pause"] != (info["interaction"] == "pause"):
                raise ValueError("暂停与归因矛盾")
            prior = EmotionState(**settings["states"][k])
            seen = Appraisal(**info["appraisal"])
            prior.update(seen)
            if (
                prior.as_dict() != info["state"]
                or choose_policy(prior, seen).mode != info["attribution"]["base_mode"]
            ):
                raise ValueError("无法用初值和事件复算实际状态或原策略")
    return rows


def distance(left, right):
    """规范化字符的最少增删改次数除以较长字符数。两句都为空时为零。"""

    def norm(s):
        return re.sub(r"\s+", "", unicodedata.normalize("NFKC", s))

    x, y = norm(left), norm(right)
    if x == y:
        return 0.0
    if len(x) < len(y):
        x, y = y, x
    last = list(range(len(y) + 1))
    for i, a in enumerate(x, 1):
        row = [i]
        for j, b in enumerate(y, 1):
            row.append(min(last[j] + 1, row[-1] + 1, last[j - 1] + (a != b)))
        last = row
    return last[-1] / len(x)


def compare(pairs):
    n = len(pairs)
    if not n:
        raise ValueError("缺少用于比较的试次")
    stats = Counter()
    total = 0.0
    for a, b in pairs:
        left, right = a["info"], b["info"]
        total += distance(a["reply"], b["reply"])
        stats["changed"] += int(a["reply"] != b["reply"])
        stats["mode"] += int(left["mode"] != right["mode"])
        stats["action"] += int(left["interaction"] != right["interaction"])
        stats["initial_policy"] += int(left["attribution"]["base_mode"] != right["attribution"]["base_mode"])
        stats["question"] += int(bool(re.search(r"[?？]", b["reply"])))
        stats["pause"] += int(right["interaction"] == "pause")
    return dict(n=n, mean_edit=round(total / n, 5), **stats)


def report(data):
    rows = validate(data)
    tasks = data["settings"]["cases"]
    by_id = {t["id"]: t["group"] for t in tasks}
    result = {}
    for group in ["all", *dict.fromkeys(by_id.values())]:
        subset = [r["branches"] for r in rows if group == "all" or group == by_id[r["id"]]]
        summary = {k: compare([(r["neutral"], r[k]) for r in subset]) for k in data["settings"]["states"]}
        # 每题取一次基线跨种子差异，不把交换顺序当成两次观测。
        summary["other_seed"] = compare(
            [(a["neutral"], b["neutral"]) for a, b in zip(subset[::2], subset[1::2], strict=True)]
        )
        result[group] = summary
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tag", required=True)
    parser.add_argument("--out", type=Path, default=HERE / "results")
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if not re.fullmatch("[A-Za-z0-9_-]+", args.tag):
        parser.error("请指定实验标签")
    settings, digest = config()
    out = args.out / f"state-{args.tag}.json"
    if args.check or out.exists():
        if not args.check and not args.resume:
            parser.error("目标记录已存在。请换一个标签或使用 --resume")
        data = json.loads(out.read_text(encoding="utf8"))
        if data["tag"] != args.tag:
            parser.error("结果标签不匹配")
        if args.check:
            if data["summary"] != report(data):
                parser.error("归档统计与原始数据不一致")
            print(json.dumps(data["summary"], ensure_ascii=False, indent=1))
            return
        validate(data, partial=True)
    else:
        data = dict(input_sha256=digest, tag=args.tag, settings=settings, rows=[])
    from dawn.llm import LocalLLM

    model = AppraisalCache(LocalLLM(pause_v2=True))
    args.out.mkdir(parents=True, exist_ok=True)
    tasks = list(schedule(settings))
    for i, (item, seed) in enumerate(tasks):
        if i < len(data["rows"]):
            continue
        data["rows"].append(trial(model, settings["states"], item, seed))
        validate(data, partial=True)
        checkpoint(out, data)
        print(f"{i + 1}/{len(tasks)}", item["id"], seed, flush=True)
    data["summary"] = report(data)
    checkpoint(out, data)
    print(json.dumps(data["summary"]["all"], ensure_ascii=False))


if __name__ == "__main__":
    main()
