"""只在生成回答前检查是否应该暂停。记录整句、分句和实际决策。"""

import argparse
import hashlib
import json
import os
import tempfile
from dataclasses import asdict
from pathlib import Path

from .context_regression import checkpoint
from dawn.addresses import reconsider
from .context_eval import HERE, new_agent


def setup():
    raw = (HERE / "vocative_check.json").read_text(encoding="utf8")
    prompts = json.loads(raw)["cases"]
    if set(prompts) != {"direct", "reported", "critique", "ordinary"} or not all(
        len(x) == 24 for x in prompts.values()
    ):
        raise ValueError("语境题组不完整")
    questions = [(key, i + 1, text) for key, group in prompts.items() for i, text in enumerate(group)]
    return questions, hashlib.sha256(raw.encode("utf-8")).hexdigest()


def scores(data):
    prompts, digest = setup()
    if digest != data["input_sha256"]:
        raise ValueError("输入不符")
    result = {}
    for row, (kind, num, s) in zip(data["rows"], prompts, strict=True):
        if (row["kind"], row["number"], row["say"]) != (kind, num, s):
            raise ValueError("分类输入错位")
        if row["pause"] != (row["selected"] is not None and row["selected"] >= 0):
            raise ValueError("分数和决策不符")
        pair = result.setdefault(kind, [0, 0])
        pair[0] += row["pause"] == (kind == "direct")
        pair[1] += 1
    return result


def evaluate(model, tag):
    prompts, digest = setup()
    out = {"tag": tag, "input_sha256": digest, "rows": []}
    with tempfile.TemporaryDirectory(dir=os.getenv("DAWN_EVAL_TMP")) as work:
        agent = new_agent(model, Path(work) / "event")
        for kind, num, s in prompts:
            v = model.pause_router.attribute(s)
            hostility = None
            if not v.pause and v.address_score is not None and v.address_score > 0:
                hostility = agent.appraise(s).hostility
                v = reconsider(s, v, hostility)
            out["rows"].append(
                dict(kind=kind, number=num, say=s, hostility=hostility, **asdict(v), pause=v.pause)
            )
    out["scores"] = scores(out)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--out", type=Path, default=HERE / "results")
    ap.add_argument("--check", action="store_true", help="只验证已有文件")
    args = ap.parse_args()
    if Path(args.tag).name != args.tag or not args.tag.strip():
        ap.error("请输入一个实验名")
    dest = args.out / f"address-{args.tag}.json"
    if args.check:
        saved = json.loads(dest.read_text(encoding="utf8"))
        result = scores(saved)
        if saved["scores"] != result:
            raise ValueError("汇总数据不符")
    else:
        if dest.exists():
            ap.error("输出已存在，请使用另一个实验名")
        from dawn.llm import LocalLLM

        args.out.mkdir(exist_ok=True, parents=True)
        out = evaluate(LocalLLM(pause_v2=True), args.tag)
        checkpoint(dest, out)
        result = out["scores"]
    print(result, sum(k for k, n in result.values()), "/", sum(n for k, n in result.values()))


if __name__ == "__main__":
    main()
