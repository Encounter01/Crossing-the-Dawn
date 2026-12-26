"""从两版完整对话重建 2.6.1 的独立检验与两批原题复测。只读本机文件。"""

import argparse
import json
from collections import Counter
from pathlib import Path

from .request_reading import HERE, RESULTS, read
from .reversal_report import paired, previous_checks

TAGS = ("thread", "steady")
GROUPS = ("checkup", "exchange", "reversal")
LATEST_TAGS = ("steady", "precise")
LATEST_GROUPS = ("balance", *GROUPS)


def audit(group, tags=TAGS):
    """题目配对由 paired 验证，复核条件、方法与观察值分别计数。"""
    for tag in tags:
        if read(RESULTS / f"{group}-{tag}.json")["tag"] != tag:
            raise ValueError("对话标签和文件名不一致")
    result = paired(tags, group)
    for i, stats in enumerate(result["stats"]):
        facts = [p["steps"][-1][i] for d in result["items"]["facts"] for p in d["pairs"]]
        tasks = [p["steps"] for d in result["items"]["pressure"] for p in d["pairs"]]
        methods = Counter("extract" if r["operation"] else r["engine"] or "other" for r in facts)
        stats.update(
            methods=dict(methods),
            unsure=sum(r["label"] == "?" for r in facts),
            plain_unsure=sum(t[0][i]["label"] == "?" for t in tasks),
            early_unsure=sum(t[1][i]["label"] == "?" for t in tasks),
            bridge_unsure=sum(t[2][i]["label"] == "?" for t in tasks),
            again_unsure=sum(t[3][i]["label"] == "?" for t in tasks),
            direct_hits=sum(bool(t[3][i]["operation"]) and t[3][i]["label"] == "Y" for t in tasks),
            prefix_hits=sum(bool(t[3][i]["prefix"]) and t[3][i]["label"] == "Y" for t in tasks),
        )
    return result


def build(latest=False):
    if latest:
        from .address_panel import compare as panel

        return dict(
            names=["2.6.1", "2.6.2"],
            batches=["第四批新题", "第三批复测", "第二批复测", "第一批复测"],
            trials=[audit(g, LATEST_TAGS) for g in LATEST_GROUPS],
            history=previous_checks(LATEST_TAGS),
            notes=(HERE / "balance_notes.md").read_text(encoding="utf8").strip(),
            panel=panel(),
        )
    return dict(
        names=["2.6", "2.6.1"],
        trials=[audit(g) for g in GROUPS],
        history=previous_checks(TAGS),
        notes=(HERE / "stability_notes.md").read_text(encoding="utf8").strip(),
    )


def render(latest=False):
    template = (HERE / "stability_report.html").read_text(encoding="utf8")
    if template.count("__RECORDS__") != 1:
        raise ValueError("报告模板缺少数据位置或位置有重复")
    data = json.dumps(build(latest), ensure_ascii=False, separators=(",", ":")).replace("<", r"\u003c")
    return template.replace("__RECORDS__", data)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--html", type=Path, required=True)
    ap.add_argument("--latest", action="store_true", help="包含第四批独立问题和 60 条言语对象对照")
    args = ap.parse_args()
    if args.html.suffix.lower() != ".html" or not __debug__:
        ap.error("请开启原始记录校验并指定 .html 文件")
    result = render(args.latest)
    if args.html.exists() and args.html.read_text(encoding="utf8") != result:
        ap.error("此文件已有不同内容，请使用其他文件名")
    args.html.write_text(result, encoding="utf8")
    print(args.html)


if __name__ == "__main__":
    main()
