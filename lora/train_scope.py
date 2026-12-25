"""成对训练批评和攻击。与 v2 相同的基座、提示和分类器，只增补训练输入。"""

import argparse
import json
from pathlib import Path

from dawn.attribution import CONTEXT_PROMPT
from lora.fit_critique import stance_examples
from lora.train_attribution import HERE, store
from lora.train_context_head import train


def examples():
    labels = stance_examples()
    data = json.loads((HERE / "scope_contrasts.json").read_text(encoding="utf-8"))

    def add(text, label):
        if not text.strip() or labels.setdefault(text, label) != label:
            raise ValueError("空样本或语境标签冲突")

    for n, (critique, attack) in enumerate(data["pairs"]):
        task = data["tails"][n % len(data["tails"])]
        for s, label in ((critique, 0), (attack, 1)):
            add(s, label)
            add(s + task, label)
        add(data["reports"][n % len(data["reports"])].format(s=attack), 0)
    for s in data["mixed"]:
        add(s, 1)
    return labels


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", required=True, type=Path)
    args = ap.parse_args()
    if args.out.exists() or args.out.suffix != ".npz":
        ap.error("请给一个新的 .npz 文件名")
    from dawn.llm import DEFAULT_MODEL_DIR, LocalLLM

    model = LocalLLM(adapter_dir=str(Path(DEFAULT_MODEL_DIR).parent / "dawn-lora-ablB"))
    parameters, meta = train(model, examples())
    store(args.out, parameters, meta, CONTEXT_PROMPT)
    print(meta, args.out)


if __name__ == "__main__":
    main()
