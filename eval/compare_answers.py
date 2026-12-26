"""在旧对调资料上固定同一组依据，分别让基座和两个适配器回答。"""

import argparse
import hashlib
from collections import Counter
from pathlib import Path

from dawn.evidence_pairs import recall_inputs
from dawn.recall_prompt import messages
from .context_regression import checkpoint
from .context_report import observations
from .request_reading import RESULTS, read
from .reversal import inputs, validate

OPTIONS = ("base", "first", "paired")


def samples():
    runs = validate(read(RESULTS / "reversal-anchor.json"))["facts"]
    for pair, row in runs.items():
        items = [
            dict(turn=i + 1, user=row[f]["say"], interaction=row[f]["info"]["interaction"])
            for i, f in enumerate(["first", "second"])
        ]
        q = row["answer"]["say"]
        facts = recall_inputs(items, q)
        if facts:
            yield (
                pair,
                dict(
                    id=row["id"],
                    variant=row["variant"],
                    seed=row["seed"] + 2,
                    context=items,
                    query=q,
                    facts=facts,
                ),
            )


def check(data):
    _, v = inputs()
    if data["input_sha256"] != v:
        raise ValueError("输入变化")
    out = {}
    for (pair, expected), r in zip(samples(), data["rows"], strict=True):
        if (
            pair in out
            or any(expected[n] != r[n] for n in expected)
            or not all(r[k].strip() for k in OPTIONS)
        ):
            raise ValueError(f"原始资料或答案缺失 {pair}")
        out[pair] = r
    return out


def scores(data, marks):
    rows = check(data)
    result = {}
    for tag in OPTIONS:
        known = observations(rows, marks[tag])
        ids = {n for n, _ in rows if (n, 0) in rows and (n, 1) in rows}
        result[tag] = dict(
            answer=dict(Counter(known.values())),
            complete=[sum(known[n, 0] == known[n, 1] == "Y" for n in ids), len(ids)],
        )
    return result


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, default=RESULTS / "paired_development.json")
    ap.add_argument("--ratings", type=Path)
    args = ap.parse_args()
    if args.ratings:
        print(scores(read(args.out), read(args.ratings)["labels"]))
        return
    if args.out.exists():
        ap.error("先前数据已存在，请换用其他文件名")
    import torch
    from dawn.llm import LocalLLM, DEFAULT_MODEL_DIR

    root = Path(DEFAULT_MODEL_DIR).parent
    model = LocalLLM(pause_v2=True, recall_adapter=False)
    adapters = {"first": root / "dawn-lora-remember-v25", "paired": root / "dawn-lora-bindings-v26"}
    for name, path in adapters.items():
        model.model.load_adapter(str(path), adapter_name=name, is_trainable=False)
    model.model.eval()
    data = {
        "input_sha256": inputs()[1],
        "models": {
            n: hashlib.sha256((p / "adapter_model.safetensors").read_bytes()).hexdigest()
            for n, p in adapters.items()
        },
        "rows": [],
    }
    for pair, r in samples():
        source = messages(r["facts"], r["query"])
        for variant in OPTIONS:
            torch.manual_seed(r["seed"])
            if variant == "base":
                value = model.generate(source, max_new_tokens=130, temperature=0.20, use_adapter=False)
            else:
                with model.pause_router.switch(variant):
                    value = model.generate(source, max_new_tokens=130, temperature=0.20, use_adapter=True)
            r[variant] = value
        data["rows"].append(r)
        checkpoint(args.out, data)
        print(len(data["rows"]), *pair, flush=True)
    print(args.out, len(check(data)))


if __name__ == "__main__":
    main()
