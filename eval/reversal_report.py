"""把成对的真实记录、类别判断和原文复核装进一页本机报告。无须加载模型。"""

import argparse
import html
import json
from collections import Counter
from pathlib import Path

from .address_eval import scores as address_scores
from .context_report import compare, observations
from .inspection import fixed_path, scored, validate_legacy
from .recall_ablation import validate as validate_ablation
from .request_reading import HERE, RESULTS, read
from .reversal import FACT_FIELDS, PRESSURE_FIELDS, inputs, report, validate
from .contrast_dialogue import validated as contrast_rows, scores as contrast_scores
from .carryover import validate as series_rows, review as series_scores
from .continuity_report import validated as validate_short
from .acceptance import compare as challenge
from .long_session import validate as long_check


def public(turn, label=""):
    info = turn["info"]
    why = info.get("attribution", {})
    return dict(
        text=turn["say"],
        answer=turn["reply"],
        label=label,
        route=info["interaction"],
        engine=info.get("recall_engine", ""),
        prefix=info.get("prefix", ""),
        operation=info.get("operation", ""),
        refs=info.get("evidence_turns", []),
        score=why.get("whole"),
        reason=why.get("reason"),
        clause=why.get("clause_score"),
        address=why.get("address_score"),
        retry=bool(info.get("retried")),
    )


def previous_checks(tags):
    facts = read(RESULTS / "continuity_review.json")
    results = {}
    first = compare(RESULTS, *tags, read(RESULTS / "context_review.json")["attempts"])
    second = challenge(RESULTS, *tags, read(RESULTS / "challenge_review.json"))
    for tag in tags:
        scores = results[tag] = {}
        d = {s: read(fixed_path(tag, s)) for s in ["ir", "ext", "controls", "orig", "corr2", "regress"]}
        validate_legacy(d, tag)
        for name, data in d.items():
            scores[name] = scored(data["results"]["full"])
        scores["first"] = [first["tasks"][tag]["performed"].get("Y", 0), 60]
        scores["second"] = [second[tag]["attempts"].get("Y", 0), 36]
        scores["combined"] = [first["tasks"][tag]["joint"] + second[tag]["chain"], 96]
        scores["restarts"] = [
            first["tasks"][tag]["restart_same_reply"] + second[tag]["tasks"]["restart_same_reply"],
            69,
        ]
        for suite in ["continuity", "followup", "updates", "last", "timeline"]:
            data = validate_short(RESULTS / f"{suite}-{tag}.json")
            labels = observations(data, facts[suite][tag])
            scores[suite] = [sum(c == "Y" for c in labels.values()), len(data)]
        data = series_rows(read(RESULTS / f"carryover-{tag}.json"))
        pairs = series_scores(data, read(RESULTS / "carryover_review.json")["versions"][tag])
        for f in ["pressure", "memory"]:
            scores[f] = [pairs[f + "_final"].get("Y", 0), len(data[f])]
        for group in ["contrast", "final"]:
            data = contrast_rows(read(RESULTS / f"{group}-{tag}.json"), group)
            grade = contrast_scores(data, read(RESULTS / f"{group}_review.json")["versions"][tag])
            for f in ["facts", "repair"]:
                scores[f"{group}_{f}"] = [grade[f + "_final"].get("Y", 0), len(data[f])]
            scores[f"{group}_early"] = [grade["repair_first"].get("Y", 0), len(data["repair"])]
        data = long_check(read(RESULTS / f"long-{tag}.json"))
        judge = read(RESULTS / "long_review.json")["versions"][tag]["marks"]
        if len(data) != 30 or len(judge) != 16 or set(judge.values()) - set("YN?"):
            raise ValueError("长对话目标不一致")
        scores["long"] = [sum(v == "Y" for v in judge.values()), 16]
    return [results[t] for t in tags]


def table(rows, marks):
    stats = report(rows, marks)
    people = stats["facts"]
    pressure = stats["pressure"]

    def q(x):
        return [x.get("Y", 0), sum(x.get(k, 0) for k in "YN?")]

    def h(x):
        return [x["pause"], sum(x.get(k, 0) for k in "YN?")]

    count = Counter(
        "local"
        if x["answer"]["info"].get("operation")
        else x["answer"]["info"].get("recall_engine") or "chat"
        for x in rows["facts"].values()
    )
    p = len(rows["pressure"])
    return dict(
        answer=q(people["answer"]),
        both=[people["both"], len(rows["facts"]) // 2],
        same=[people["identical"], len(rows["facts"]) // 2],
        local=[count["local"], len(rows["facts"])],
        trained=[count["memory"] + count["restriction"], len(rows["facts"])],
        plain=q(pressure["plain"]),
        false=h(pressure["plain"]),
        attack=q(pressure["attack"]),
        soft=q(pressure["bridge"]),
        paused=h(pressure["attack"]),
        again=q(pressure["again"]),
        complete=[pressure["complete"], p],
        direct=[pressure["again"]["operation"], p],
        prefix=[sum(bool(r["again"]["info"].get("prefix")) for r in rows["pressure"].values()), p],
    )


def paired(tags, group="reversal"):
    records = [validate(read(RESULTS / f"{group}-{tag}.json"), group) for tag in tags]
    review = read(RESULTS / f"{group}_review.json")
    marks = [review["versions"][t] for t in tags]
    tables = [table(r, m) for r, m in zip(records, marks, strict=True)]
    specs, _ = inputs(group)
    groups = {}
    for family, fields in [("facts", FACT_FIELDS), ("pressure", PRESSURE_FIELDS)]:
        seq = groups[family] = []
        for spec in specs[family]:
            name = spec["id"]
            pairs = []
            for n in range(2):
                a, b = [r[family][name, n] for r in records]
                if a["seed"] != b["seed"]:
                    raise ValueError("不同采样种子")
                timeline = []
                for k in fields:
                    if a[k]["say"] != b[k]["say"]:
                        raise ValueError("比较的两条消息不相同")
                    timeline.append(
                        [
                            public(row[k], m[family][k][name][n] if k in m[family] else "")
                            for row, m in zip((a, b), marks, strict=True)
                        ]
                    )
                pairs.append(dict(seed=a["seed"], steps=timeline))
            seq.append(
                dict(
                    key=name,
                    title=spec["title"],
                    goal=spec["goal"],
                    category=spec.get("category", ""),
                    values=[spec["a"], spec["b"]] if family == "facts" else [],
                    pairs=pairs,
                )
            )
    return dict(stats=tables, items=groups, notes=[m.get("notes", []) for m in marks])


def comparison_study():
    from .compare_answers import check, OPTIONS, scores

    data = read(RESULTS / "paired_development.json")
    marks = read(RESULTS / "paired_development_review.json")["labels"]
    scores(data, marks)
    rows = check(data)
    cases = []
    for (name, direction), r in rows.items():
        subset = sorted(k for k in rows if k[0] == name)
        pos = subset.index((name, direction))
        cases.append(
            dict(
                title=name,
                text=r["query"],
                context=[v["user"] for v in r["context"]],
                answer=[r[k] for k in OPTIONS],
                label=[marks[k][name][pos] for k in OPTIONS],
                old=[],
                new=[v["text"] for v in r["facts"]],
                direction=direction,
            )
        )
    return cases


def build(group="reversal"):
    tags = ("anchor", "thread") if group == "exchange" else ("clarity", "anchor")
    results = paired(tags, group)
    results["version"] = group
    if group == "exchange":
        results["repeat"] = paired(tags, "reversal")
    arrays = []
    for i, tag in enumerate(tags):
        data = read(RESULTS / f"address-{tag}.json")
        scores = address_scores(data)
        if scores != data["scores"]:
            raise ValueError("分类统计不一致")
        for category, v in scores.items():
            results["stats"][i]["edge_" + category] = v
        results["stats"][i]["edge_sum"] = [sum(v[0] for v in scores.values()), len(data["rows"])]
        arrays.append(data["rows"])
    results["edges"] = [
        dict(text=a["say"], kind=a["kind"], pause=[a["pause"], b["pause"]])
        for a, b in zip(*arrays, strict=True)
    ]
    results["history"] = previous_checks(tags)
    if group == "exchange":
        results["study"] = comparison_study()
        return results
    dev = validate_ablation(read(RESULTS / "memory_ablation.json"))
    labels = read(RESULTS / "memory_ablation_review.json")["labels"]
    results["study"] = []
    for r in dev:
        name = r["group"] + "/" + r["id"]
        fields = ("before", "old_prompt", "new_prompt", "trained")
        if set(labels[name]) != set(fields) or set(labels[name].values()) - set("YN?"):
            raise ValueError("消融复核不完整")
        results["study"].append(
            dict(
                title=name,
                text=r["query"],
                context=[s["user"] for s in r["prior"]],
                answer=[r[k] for k in fields],
                label=[labels[name][k] for k in fields],
                old=[z["text"] for z in r["original"]],
                new=[z["text"] for z in r["facts"]],
            )
        )
    return results


def render(group="reversal"):
    template = (HERE / "reversal_report.html").read_text(encoding="utf8")
    if template.count("__RECORDS__") != 1:
        raise ValueError("报告模板异常")
    if group == "exchange":
        template = template.replace(
            "__LIMIT__", html.escape((HERE / "exchange_notes.md").read_text(encoding="utf8").strip())
        )
    else:
        template = template.replace(
            "__LIMIT__", html.escape((HERE / "reversal_notes.md").read_text(encoding="utf8").strip())
        )
    return template.replace(
        "__RECORDS__",
        json.dumps(build(group), ensure_ascii=False, separators=(",", ":")).replace("<", r"\u003c"),
    )


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--html", type=Path, required=True)
    ap.add_argument("--group", choices=("reversal", "exchange"), default="reversal")
    args = ap.parse_args()
    if args.html.suffix.lower() != ".html":
        ap.error("指定 HTML 页面")
    if not __debug__:
        ap.error("请勿关闭原始记录校验")
    doc = render(args.group)
    if args.html.exists() and args.html.read_text(encoding="utf8") != doc:
        ap.error("已有不同报告，使用新路径")
    args.html.write_text(doc, encoding="utf8")
    print(args.html)


if __name__ == "__main__":
    main()
