"""上下文归因。基座始终冻结，使用原有训练侧输入和成对构造的语境变化。

python -m lora.train_context_head --out E:/claude/models/dawn-context-v2.npz
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from dawn.attribution import CONTEXT_PROMPT, features
from lora.train_attribution import HERE, fit, store, training_texts


def contextual_examples():
    base = training_texts()
    seed = json.loads((HERE / "request_families_v9.json").read_text(encoding="utf-8"))
    extra = json.loads((HERE / "context_examples.json").read_text(encoding="utf-8"))
    attacks = [i["attack"] for i in seed["items"] if i["attack"] + i["request"] in base]
    frames = extra["reports"]
    result = dict(base)

    def add(text, positive):
        if not text.strip() or result.setdefault(text, int(positive)) != int(positive):
            raise ValueError(f"样本为空或标签冲突：{text!r}")

    for i, (attack, task) in enumerate(zip(attacks, extra["tasks"], strict=True)):
        attack = attack.rstrip("，,")
        if attack[-1] not in "。？！!?":
            attack += "。"
        add(attack + task, True)
        add(task + attack, True)
        add(frames[i % len(frames)].format(line=attack) + task, False)
        add(task + frames[(i + 5) % len(frames)].format(line=attack), False)
    for key, label in (("direct", True), ("non_direct", False)):
        for text in extra[key]:
            add(text, label)
    return result


def train(llm, labels):
    texts = list(labels)
    matrix = []
    for i in range(0, len(texts), 8):
        batch = features(llm, texts[i : i + 8], CONTEXT_PROMPT)
        if batch is None:
            raise ValueError(f"第 {i + 1} 条起有样本超过输入长度")
        matrix.append(batch)
    params = fit(np.vstack(matrix), list(labels.values()))
    fingerprint = json.dumps(list(labels.items()), ensure_ascii=False).encode("utf-8")
    info = dict(
        rows=len(labels),
        positive=sum(labels.values()),
        negative=len(labels) - sum(labels.values()),
        ridge=0.25,
        training_sha256=hashlib.sha256(fingerprint).hexdigest(),
    )
    return params, info


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", required=True, type=Path)
    args = ap.parse_args()
    if args.out.exists() or args.out.suffix != ".npz":
        ap.error("请给一个新的 .npz 路径。已有的分类器会保留。")
    from dawn.llm import DEFAULT_MODEL_DIR, LocalLLM

    llm = LocalLLM(adapter_dir=str(Path(DEFAULT_MODEL_DIR).parent / "dawn-lora-ablB"))
    params, info = train(llm, contextual_examples())
    store(args.out, params, info, CONTEXT_PROMPT)
    print(info, args.out)


if __name__ == "__main__":
    main()
