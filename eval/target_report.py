"""从实际回复复核独立的 24 × 5 语境检验和 12 × 5 复测。"""

import argparse
import json
from pathlib import Path

from .address_panel import compare, CONTEXTS, validate
from .stability_report import audit, LATEST_GROUPS, previous_checks
from .request_reading import HERE, RESULTS, read
from lora.train_target import training_digest, examples

TAGS = ("precise", "target")


def study(group):
    pair = compare(TAGS, group)
    details = []
    for trial in pair["stats"]:
        direct = trial["groups"]["direct"]
        others = [trial["groups"][n] for n in CONTEXTS[1:]]
        n = sum(x["total"] for x in others)
        details.append(
            dict(
                acted=[direct.get("Y", 0), direct["total"]],
                act_unsure=direct.get("?", 0),
                missed=[sum(x["pause"] for x in others), n],
                success=[sum(x.get("Y", 0) for x in others), n],
                unsure=sum(x.get("?", 0) for x in others),
                local=[sum(x["operation"] for x in others), n],
                joint=[trial["all_five"], direct["total"]],
            )
        )
    pair["totals"] = details
    src = validate(read(RESULTS / f"{group}-target.json"), group=group)
    for raw, out in zip(src, pair["rows"], strict=True):
        attr = raw["info"]["attribution"]
        out["review"] = [attr.get("target_whole"), attr.get("target_name")]
    return pair


def decision(data):
    """上线的独立证据与负向对照。不可由旧题的好成绩抵消独立试题的退步。"""
    independent, earlier = data["studies"]
    a, b = independent["totals"]
    old, new = earlier["totals"]
    return dict(
        direct=b["acted"][0] < a["acted"][0],
        false_alarms=b["missed"][0] <= a["missed"][0],
        fulfilled=b["success"][0] >= a["success"][0],
        older=new["acted"][0] <= old["acted"][0]
        and new["missed"][0] <= old["missed"][0]
        and new["success"][0] >= old["success"][0],
        joint=b["joint"][0] >= a["joint"][0] and new["joint"][0] >= old["joint"][0],
        no_extra_unsure=b["act_unsure"] <= a["act_unsure"],
    )


def build(preview=False):
    model = read(RESULTS / "target_training.json")
    labels = examples()
    if not (
        model["training_sha256"] == training_digest()
        and model["rows"] == len(labels)
        and model["positive"] == sum(labels.values())
        and model["negative"] == len(labels) - sum(labels.values())
    ):
        raise ValueError("无法复现训练材料")
    result = dict(model=model, studies=[study(g) for g in ("voices", "panel")])
    result["decision"] = decision(result)
    if preview:
        return result
    result["notes"] = (HERE / "target_notes.md").read_text(encoding="utf8").strip()
    result["names"] = ["2.6.2", "2.7"]
    result["history"] = previous_checks(TAGS)
    result["trials"] = [audit(group, TAGS) for group in LATEST_GROUPS]
    return result


def render():
    page = (HERE / "target_report.html").read_text(encoding="utf8")
    styles = (
        (HERE / "stability_report.html")
        .read_text(encoding="utf8")
        .partition("<style>")[2]
        .partition("</style>")[0]
    )
    if page.count("__RECORDS__") != 1 or page.count("__STYLE__") != 1 or not styles:
        raise ValueError("报告模板不完整")
    return page.replace("__STYLE__", styles).replace(
        "__RECORDS__", json.dumps(build(), ensure_ascii=False, separators=(",", ":")).replace("<", r"\u003c")
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    options = p.add_mutually_exclusive_group(required=True)
    options.add_argument("--check", action="store_true")
    options.add_argument("--html", type=Path)
    a = p.parse_args()
    if a.check:
        data = build(True)
        print(json.dumps([d["totals"] for d in data["studies"]], ensure_ascii=False))
        print(json.dumps(data["decision"], ensure_ascii=False))
        return
    if not __debug__ or a.html.suffix.lower() != ".html":
        p.error("请启用验证并指定 .html 输出文件")
    doc = render()
    if a.html.exists() and a.html.read_text(encoding="utf8") != doc:
        p.error("不能覆盖其他文件")
    a.html.write_text(doc, encoding="utf8")
    print(a.html)


if __name__ == "__main__":
    main()
