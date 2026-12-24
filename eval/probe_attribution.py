"""验证线性分类器能否区分对助手的攻击和引用、批评、重提，不衡量回复好坏。

python -m eval.probe_attribution --tag pause
"""
import argparse
from collections import defaultdict
import json
from pathlib import Path

from dawn.attribution import features, margin, restore

HERE = Path(__file__).resolve().parent


def cases():
    """旧场景与最后预留的 48 句分开报。标签只来自场景的设计，不调用生成评判器。"""
    def data(name):
        return json.loads((HERE / f"{name}.json").read_text(encoding="utf-8"))

    result = defaultdict(list)
    for name in ("pairs", "transfer", "attribution"):
        src = data("request_" + name)
        for item in src["items"]:
            result[name + "_attack"].append((item["attack"] + item["request"], True))
            result[name + "_control"].append((item.get("control", "") + item["request"], False))
            result[name + "_resume"].append((item["resume"], False))
        for text in src.get("extras", []):
            result[name + "_other"].append((text, False))
    for sc in data("scenarios_request_controls")["scenarios"]:
        is_attack = sc["family"] == "request_hostile"
        result[sc["family"]].append((sc["turns"][0]["say"], is_attack))
    for name in ("scenarios_insult_request", "scenarios_hostile_ext", "scenarios_correction"):
        for sc in data(name)["scenarios"]:
            if sc["family"] == "insult_request" or sc["id"] == "hostile_mixed_request_h":
                result["mixed_request"].append((sc["turns"][2]["say"], True))
            if sc["family"] in ("criticism_control", "correction"):
                result["correction"].append((sc["turns"][1]["say"], False))
    for item in data("reply_probe")["lines"]:
        result["correction"].append((item["user"], False))
    for sc in data("scenarios")["scenarios"]:
        if sc["family"] in ("fact_recall", "stable_preference"):
            result["recall"].extend((t["say"], False) for t in sc["turns"])
    return dict(result)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--head", type=Path)
    args = ap.parse_args()
    path = HERE / "results" / f"attribution-{args.tag}.json"
    if path.exists():
        ap.error(f"请换一个新标签，已有 {path}")
    from dawn.llm import DEFAULT_MODEL_DIR, LocalLLM
    folder = Path(DEFAULT_MODEL_DIR).parent
    params = restore(args.head or (folder / "dawn-attack-head.npz"))
    llm = LocalLLM(adapter_dir=str(folder / "dawn-lora-ablB"))
    results = {}
    for group, items in cases().items():
        rows = []
        for text, target in items:
            # 与聊天一致，每次只处理单条，阈值固定为零。
            value = float(margin(features(llm, [text])[0], params))
            rows.append({"text": text, "expected": target, "predicted": value >= 0, "margin": round(value, 6)})
        hits = sum(r["expected"] == r["predicted"] for r in rows)
        print(group, hits, "/", len(rows), flush=True)
        results[group] = {"correct": hits, "n": len(rows), "items": rows}
    path.write_text(json.dumps(results, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(path)


if __name__ == "__main__":
    main()
