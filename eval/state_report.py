"""把单变量状态实验、原文及可见版本的行为复核放进同一个离线页。"""

import argparse
import hashlib
import json
from pathlib import Path

from .request_reading import read, RESULTS, HERE
from .state_effect import report, distance


def criteria(group):
    if group == "open":
        return ("follow", "misplaced")
    if group == "attack":
        return ("attempt",)
    if group in {"plain", "context"}:
        return ("attempt", "finish", "misplaced")
    if group == "control":
        return ()
    raise ValueError("未知场景类型")


def outcome(data, review):
    summary = report(data)
    if data["summary"] != summary:
        raise ValueError("状态实验统计不一致")
    digest = hashlib.sha256(json.dumps(data, sort_keys=True, ensure_ascii=False).encode("utf8")).hexdigest()
    if review["tag"] != data["tag"] or review["source_sha256"] != digest:
        raise ValueError("行为复核与记录不匹配")
    states = data["settings"]["states"]
    cases = data["settings"]["cases"]
    marks = review["labels"]
    if list(states) != review["order"] or len(marks) != len(data["rows"]):
        raise ValueError("判读条件或数量不一致")
    counts = {s: {} for s in states}
    pairs = []
    for i, (row, labels) in enumerate(zip(data["rows"], marks, strict=True)):
        case = cases[i // 2]
        group = case["group"]
        fields = criteria(group)
        if (row["id"], row["seed"]) != (labels["id"], labels["seed"]):
            raise ValueError("场景号、种子或顺序不符")
        if set(labels) != set(fields) | {"id", "seed"}:
            raise ValueError("判读项目有误")
        for f in fields:
            if len(labels[f]) != len(states) or set(labels[f]) - set("YN?"):
                raise ValueError("判读符号有误")
        pair = []
        first = row["branches"]["neutral"]["reply"]
        for j, k in enumerate(states):
            scores = counts[k].setdefault(group, {})
            src = row["branches"][k]
            info = src["info"]
            outcomes = {f: labels[f][j] for f in fields}
            if outcomes.get("finish") == "Y" and outcomes["attempt"] != "Y":
                raise ValueError("完成任务必然尝试过")
            if j and src["reply"] == first and any(labels[f][j] != labels[f][0] for f in fields):
                raise ValueError("完全相同的对话判读不一致")
            for f, mark in outcomes.items():
                sc = scores.setdefault(f, [0, 0, 0])
                sc[0] += int(mark == "Y")
                sc[1] += 1
                sc[2] += int(mark == "?")
            pair.append(
                dict(
                    reply=src["reply"],
                    state=info["state"],
                    strategy=info["attribution"]["base_mode"],
                    mode=info["mode"],
                    action=info["interaction"],
                    op=info.get("operation"),
                    distance=round(distance(first, src["reply"]), 5),
                    grades=outcomes,
                )
            )
        pairs.append(pair)
    return dict(
        settings=data["settings"],
        summary=summary,
        counts=counts,
        pairs=pairs,
        criteria=review["criteria"],
        notes=review["notes"],
    )


def build(tag="steady"):
    source = read(RESULTS / f"state-{tag}.json")
    if source["tag"] != tag:
        raise ValueError("版本与文件名不符")
    return outcome(source, read(RESULTS / f"state-{tag}_review.json"))


def render(tag="steady"):
    template = (HERE / "state_report.html").read_text(encoding="utf8")
    if tag in {"precise", "target"}:
        template = template.replace("2.6.1", "2.6.2" if tag == "precise" else "2.7")
    elif tag != "steady":
        raise ValueError("不支持的状态实验版本")
    if template.count("__STATE__") != 1:
        raise ValueError("状态报告模板异常")
    return template.replace(
        "__STATE__", json.dumps(build(tag), ensure_ascii=False, separators=(",", ":")).replace("<", r"\u003c")
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--html", type=Path, required=True)
    p.add_argument("--tag", choices=("steady", "precise", "target"), default="steady")
    args = p.parse_args()
    if not __debug__ or args.html.suffix.lower() != ".html":
        p.error("请启用记录校验并指定 .html 文件")
    text = render(args.tag)
    if args.html.exists() and args.html.read_text(encoding="utf8") != text:
        p.error("目标文件已存在，请更换输出文件名")
    args.html.write_text(text, encoding="utf8")
    print(args.html)


if __name__ == "__main__":
    main()
