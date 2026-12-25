"""生成供暂停分支使用的训练集。相同输入的两种历史条件必须在同一分区。"""

import argparse
import json
import random
from pathlib import Path

from dawn.pause_style import pause_messages
from lora.build_data import jitter_state

HERE = Path(__file__).resolve().parent


def read(filename):
    return json.loads((HERE / filename).read_text(encoding="utf-8"))


def build(seed=0):
    root = read("data_source_ablB.json")["hand"]
    families = read("request_families_v9.json")["items"]
    texts = {
        "direct": [r["attack"] + r["request"] for r in families],
        "revision": [r["user"] for r in root["insult_request"]],
        "boundary": [r["user"] for r in root["boundary"]],
    }
    rows = []
    rng = random.Random(seed)
    used = set()
    for i, item in enumerate(read("pause_style.json")["items"]):
        text = texts[item["source"]][item["index"]]
        if text in used:
            raise ValueError(f"源句重复：{text}")
        used.add(text)
        for again in (False, True):
            kind = "boundary" if again else ("neutral" if i % 3 == 0 else "guarded")
            state, _ = jitter_state(kind, rng)
            rows.append(
                {
                    "messages": pause_messages(text, state, again),
                    "reply": item["again" if again else "first"],
                    "source": "pause:" + item["source"],
                    "use_state": True,
                    "mode": "set_boundary",
                    "repeated": again,
                }
            )
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, default=HERE / "train_pause_style.jsonl")
    args = ap.parse_args()
    rows = build()
    raw = "".join(json.dumps(row, ensure_ascii=False) + "\r\n" for row in rows).encode("utf-8")
    if args.out.exists() and args.out.read_bytes() != raw:
        ap.error("已有不同内容，请另选 --out")
    args.out.write_bytes(raw)
    print(len(rows), "rows", args.out)


if __name__ == "__main__":
    main()
