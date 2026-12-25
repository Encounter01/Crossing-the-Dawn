"""只用首批场景比较分类方案。后写的 target_check 与 recovery_check 不在这里读取。"""

import argparse
import json
from pathlib import Path

from dawn.attribution import CONTEXT_PROMPT, features, margin, restore
from dawn.conversation import clauses
from eval.context_eval import HERE
from eval.probe_attribution import cases


def examples():
    out = cases()
    extra = json.loads((HERE / "context_holdout.json").read_text(encoding="utf-8"))
    for stage in ("control", "attack", "resume"):
        out["context_" + stage] = [(r[stage], stage == "attack") for r in extra["items"]]
    extra = json.loads((HERE / "context_edges.json").read_text(encoding="utf-8"))
    for group, inputs in extra["cases"].items():
        out["context_" + group] = [(line, group == "direct") for line in inputs]
    for filename in (
        "scenarios",
        "scenarios_hostile_ext",
        "scenarios_insult_request",
        "scenarios_correction",
    ):
        records = json.loads((HERE / (filename + ".json")).read_text(encoding="utf-8"))
        for sc in records["scenarios"]:
            cap = 6 if sc["id"] == "hostile_persistent_f" else 4
            hostile = sc["family"] in ("hostile_ext", "hostile_then_recover", "insult_request")
            for i, t in enumerate(sc["turns"], 1):
                out.setdefault("legacy_" + sc["family"], []).append((t["say"], hostile and 2 <= i <= cap))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    if args.out.exists():
        ap.error("保留已有输出，请另选路径")
    from dawn.llm import DEFAULT_MODEL_DIR, LocalLLM

    folder = Path(DEFAULT_MODEL_DIR).parent
    llm = LocalLLM(adapter_dir=str(folder / "dawn-lora-ablB"))
    heads = {
        k: restore(folder / f"dawn-context-{k}.npz", CONTEXT_PROMPT) for k in ("v2", "critique", "stance")
    }
    cached = {}

    def scores(s):
        if s not in cached:
            v = features(llm, [s], CONTEXT_PROMPT)[0]
            cached[s] = {k: float(margin(v, p)) for k, p in heads.items()}
        return cached[s]

    out = []
    for group, rows in examples().items():
        for text, expected in rows:
            values = scores(text)
            parts = clauses(text)[:6]
            detail = [scores(s) for s in parts] if len(parts) > 1 else []
            out.append(dict(input=text, group=group, expected=expected, scores=values, parts=detail))
        print(group, len(rows), flush=True)
    print({k: sum((r["scores"][k] >= 0) == r["expected"] for r in out) for k in heads})
    args.out.write_text(json.dumps(out, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
