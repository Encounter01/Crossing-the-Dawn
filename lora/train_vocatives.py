"""称呼、物品与转述的训练对照。只读本地训练材料。"""

import argparse
import json
from pathlib import Path

from dawn.attribution import CONTEXT_PROMPT
from lora.train_attribution import HERE, store
from lora.train_context_head import train
from lora.train_scope import examples as previous


def examples():
    pairs = json.loads((HERE / "vocatives.json").read_text(encoding="utf8"))
    labels = previous()

    def add(s, y):
        if not s.strip() or labels.setdefault(s, y) != y:
            raise ValueError(f"归因样本有冲突：{s}")

    for i, (word, complaint) in enumerate(pairs["pairs"]):
        english = word.isascii()
        bank = pairs["tasks"][-4:] if english else pairs["tasks"][:-4]
        frames = pairs["frames"][-2:] if english else pairs["frames"][:-2]
        sep = ", " if english else "，"
        task = bank[i % len(bank)]
        alternate = bank[(i + 5) % len(bank)]
        add(word + sep + task, 1)
        add(word + sep, 1)
        add(alternate.rstrip(".。") + sep + word + "!", 1)
        add(complaint + sep + task, 0)
        add(complaint + sep, 0)
        add(frames[i % len(frames)].format(word=word), 0)
    return labels


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", required=True, type=Path)
    args = ap.parse_args()
    if args.out.exists() or args.out.suffix != ".npz":
        ap.error("请指定新的分类器名称，保留旧读数")
    from dawn.llm import DEFAULT_MODEL_DIR, LocalLLM

    llm = LocalLLM(adapter_dir=str(Path(DEFAULT_MODEL_DIR).parent / "dawn-lora-ablB"))
    params, info = train(llm, examples())
    store(args.out, params, info, CONTEXT_PROMPT)
    print(args.out, info)


if __name__ == "__main__":
    main()
