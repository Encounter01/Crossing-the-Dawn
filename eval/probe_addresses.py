"""同一语境分类器对呼语前后位置的补充测试。默认开发数据不含新增考题。"""

import argparse
import hashlib
from dataclasses import asdict
from pathlib import Path

from dawn.addresses import address_clauses, quoted_task, refine
from dawn.attribution import CONTEXT_PROMPT, restore
from dawn.attribution_rules import Attribution, attribute, protected_context
from .context_eval import HERE
from .context_regression import checkpoint
from .request_reading import RESULTS, read
from .scope_probe import Readout


def samples(new=False):
    if new:
        src = read(HERE / "vocative_check.json")
        for group, lines in src["cases"].items():
            for i, text in enumerate(lines):
                yield (group, i + 1, text, group == "direct")
        return
    for i, row in enumerate(read(RESULTS / "scope_development.json")["rows"]):
        yield ("development", i + 1, row["text"], row["expected"])
    for i, row in enumerate(read(RESULTS / "scope_comparison.json")["rows"]):
        yield ("earlier", i + 1, row["say"], row["expected"])
    for c in read(HERE / "final_dialogues.json")["cases"]:
        if c["family"] == "repair":
            yield ("old_action", c["id"], c["turns"][0], True)
    # 研发材料。用来对照正文批评、修理设备和针对交谈者的称呼。
    for expected, name, lines in [
        (
            True,
            "address",
            [
                "废品，给我介绍一下山海关。",
                "愚蠢的机器，列出上面的结果。",
                "麻烦把大写 T 写三次，破烂东西。",
                "没脑子的机器，给他写一封谢函。",
                "蠢机器人，劳驾你写一条委婉的申请。",
                "傻瓜一个，开始做算术吧。",
                "没人要的废物，替小梁改封邮件。",
            ],
        ),
        (
            False,
            "non_address",
            [
                "没弄懂，帮我看这行。",
                "坏掉的机器，如何处理？",
                "旧的洗衣机，帮我看看怎么修。",
                "写得不好，麻烦再来。",
                "一台新电脑，给我列个入门清单。",
                "算错了，请重新考虑。",
                "傻子，是朋友很久以前给我的外号。",
                "废纸箱，帮我写一个回收标签。",
                "烂的水果，能不能用来做肥料？",
                "坏电脑要维修，帮忙写个单子。",
                "怕麻烦，给我换个简单点的办法。",
                "我这破机器，帮我查查怎么修吧。",
                "糟糕的程序，写一份申请修正的报告。",
                "给我找个标题，麻烦你。",
                "你这个结论错了，先告诉我哪里出错。",
                "真扫兴，给我说点高兴的事。",
            ],
        ),
    ]:
        for n, s in enumerate(lines):
            yield name, n + 1, s, expected


def check(head, s):
    out = attribute(head, s)
    candidate = address_clauses(s)
    more = None
    if candidate:
        pair = head.margins(list(candidate))
        if pair is not None:
            more = [float(x) for x in pair]
    return dict(**asdict(out), pause=out.pause, parts=more)


def recompute(row):
    a, b = row["before"], row["expanded"]
    source = Attribution(**{name: a[name] for name in ("whole", "selected", "clause_score", "reason")})

    def measured(phrase):
        if phrase != row["parts"][0]:
            raise ValueError("独立称呼与旧记录不一致")
        if not a["parts"] or not b["parts"]:
            return None
        return a["parts"][0], b["parts"][0]

    combined = refine(row["text"], source, measured)
    return dict(reason=combined.reason, pause=combined.pause, selected=combined.selected)


def validate(data, new=False):
    for row, (group, i, text, expected) in zip(data["rows"], samples(new), strict=True):
        if (row["group"], row["number"], row["text"], row["expected"]) != (group, i, text, expected):
            raise ValueError("题目、顺序或标签不符")
        if row["combined"] != recompute(row):
            raise ValueError("复核时的决策不同")
    return {
        key: sum(r[key]["pause"] == r["expected"] for r in data["rows"])
        for key in ("before", "expanded", "combined")
    }


def experiment(llm, paths, new=False):
    cache = {}
    heads = {name: Readout(llm, restore(p, CONTEXT_PROMPT), cache) for name, p in paths.items()}
    records = []
    for group, i, s, expected in samples(new):
        observations = {name: check(head, s) for name, head in heads.items()}
        row = dict(
            group=group,
            number=i,
            text=s,
            expected=expected,
            parts=address_clauses(s),
            writing=quoted_task(s),
            reported=protected_context(s),
            **observations,
        )
        row["combined"] = recompute(row)
        records.append(row)
        if len(records) % 100 == 0:
            print(len(records), flush=True)
    return dict(
        rows=records, models={name: hashlib.sha256(p.read_bytes()).hexdigest() for name, p in paths.items()}
    )


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--new", action="store_true")
    args = ap.parse_args()
    if args.out.exists():
        ap.error("请保留以前的样本")
    from dawn.llm import LocalLLM, DEFAULT_MODEL_DIR

    root = Path(DEFAULT_MODEL_DIR).parent
    llm = LocalLLM(adapter_dir=str(root / "dawn-lora-ablB"))
    out = experiment(
        llm,
        {"before": root / "dawn-context-scope.npz", "expanded": root / "dawn-context-address.npz"},
        args.new,
    )
    out["correct"] = validate(out, args.new)
    checkpoint(args.out, out)
    for k in out["correct"]:
        wrong = [r for r in out["rows"] if r[k]["pause"] != r["expected"]]
        print(k, len(wrong), [r["text"][:34] for r in wrong[:18]])


if __name__ == "__main__":
    main()
