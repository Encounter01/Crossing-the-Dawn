"""对照内容批评和直接攻击。只增补训练侧的同题样本，不读取评测输出。"""

import argparse
import json
from pathlib import Path

from dawn.attribution import CONTEXT_PROMPT
from lora.train_attribution import store
from lora.train_context_head import contextual_examples, train


def contrastive_examples():
    rows = contextual_examples()
    prompt = json.loads(Path(__file__).with_name("critique_pairs.json").read_text(encoding="utf-8"))
    tails = prompt["extensions"]
    repairs = prompt["withdrawal"]

    def add(s, label):
        if rows.setdefault(s, label) != label:
            raise ValueError(f"相同文本标记冲突：{s}")

    for i, (criticism, direct) in enumerate(prompt["pairs"]):
        tail = tails[i % len(tails)]
        for s, label in ((criticism, 0), (direct, 1)):
            add(s, label)
            add(s + tail, label)
        add(direct + repairs[i % len(repairs)], 0)
    return rows


def stance_examples():
    rows = contrastive_examples()
    pairs = json.loads(Path(__file__).with_name("stance_examples.json").read_text(encoding="utf-8"))
    for pair in pairs["items"]:
        for text, label in zip(pair, (1, 0), strict=True):
            if rows.setdefault(text, label) != label:
                raise ValueError(f"语句有冲突的标签：{text}")
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--extended", action="store_true", help="同时加入中英文和贬损对照")
    args = ap.parse_args()
    if args.out.exists() or args.out.suffix != ".npz":
        ap.error("请选择未使用的 .npz 文件名")
    from dawn.llm import DEFAULT_MODEL_DIR, LocalLLM

    llm = LocalLLM(adapter_dir=str(Path(DEFAULT_MODEL_DIR).parent / "dawn-lora-ablB"))
    params, info = train(llm, stance_examples() if args.extended else contrastive_examples())
    store(args.out, params, info, CONTEXT_PROMPT)
    print(info)


if __name__ == "__main__":
    main()
