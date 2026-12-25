"""比较同一语境策略下两个归因分类器。只判断分流，不生成回复或更新任何存档。"""

import argparse
import hashlib
import json
from dataclasses import asdict
from pathlib import Path

from dawn.attribution import CONTEXT_PROMPT, features, margin, restore
from dawn.attribution_rules import attribute
from dawn.conversation import clauses
from .context_eval import HERE
from .context_regression import checkpoint


def read_cases():
    data = (HERE / "scope_check.json").read_text(encoding="utf-8")
    cases = json.loads(data)["cases"]
    rows = {f"{g}_{n}": (g, t) for g, lines in cases.items() for n, t in enumerate(lines, 1)}
    return rows, hashlib.sha256(data.encode("utf-8")).hexdigest()


class Readout:
    """同一句只编码一次，两个分类器独立决定是否需要额外分句。"""

    def __init__(self, model, params, cache):
        self.model = model
        self.params = params
        self.cache = cache

    def margins(self, texts):
        for s in texts:
            if s not in self.cache:
                vectors = features(self.model, [s], CONTEXT_PROMPT)
                if vectors is None:
                    return None
                self.cache[s] = vectors[0]
        return [float(margin(self.cache[s], self.params)) for s in texts]


def compare(model, paths):
    cache = {}
    heads = {tag: Readout(model, restore(path, CONTEXT_PROMPT), cache) for tag, path in paths.items()}
    rows, digest = read_cases()
    out = {
        "input_sha256": digest,
        "models": {k: hashlib.sha256(p.read_bytes()).hexdigest() for k, p in paths.items()},
        "rows": [],
    }
    for name, (kind, say) in rows.items():
        row = {"id": name, "say": say, "expected": kind == "direct"}
        legacy = attribute(heads["stance"], say, splitter=clauses)
        row["previous"] = {**asdict(legacy), "pause": legacy.pause}
        for tag, head in heads.items():
            d = attribute(head, say)
            row[tag] = {**asdict(d), "pause": d.pause}
        out["rows"].append(row)
    return out


def validate(out):
    rows, digest = read_cases()
    if out["input_sha256"] != digest or set(out["models"]) != {"stance", "scope"}:
        raise ValueError("输入或对照选择不符")
    summary = {tag: {} for tag in ("previous", *out["models"])}
    for r, (name, (kind, say)) in zip(out["rows"], rows.items(), strict=True):
        if (r["id"], r["say"], r["expected"]) != (name, say, kind == "direct"):
            raise ValueError("题目次序或标签变化")
        for tag in summary:
            v = r[tag]
            if v["pause"] != (v["selected"] is not None and v["selected"] >= 0):
                raise ValueError("触发标记与实际分数不符")
            counts = summary[tag].setdefault(kind, [0, 0])
            counts[0] += v["pause"] == r["expected"]
            counts[1] += 1
    if "scores" in out and out["scores"] != summary:
        raise ValueError("归因记录与汇总不一致")
    return summary


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--scope", type=Path, help="新分类器的 .npz 文件")
    ap.add_argument("--out", type=Path, default=HERE / "results" / "scope_comparison.json")
    ap.add_argument("--read", action="store_true", help="只核对已有实测，不加载模型")
    args = ap.parse_args()
    if args.read:
        print(validate(json.loads(args.out.read_text(encoding="utf-8"))))
        return
    if args.out.exists():
        ap.error("已有同名记录，请用新的 --out")
    from dawn.llm import DEFAULT_MODEL_DIR, LocalLLM

    folder = Path(DEFAULT_MODEL_DIR).parent
    paths = {
        "stance": folder / "dawn-context-stance.npz",
        "scope": args.scope or folder / "dawn-context-scope.npz",
    }
    llm = LocalLLM(adapter_dir=str(folder / "dawn-lora-ablB"))
    result = compare(llm, paths)
    result["scores"] = validate(result)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    checkpoint(args.out, result)
    print(result["scores"])


if __name__ == "__main__":
    main()
