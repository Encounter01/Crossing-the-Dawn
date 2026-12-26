"""以同一个贬称和同一项请求反复改变指向。只用独立合成材料训练小型线性分类器。"""

import argparse
import hashlib
import json
from pathlib import Path
import random

import numpy as np

from dawn.attribution import features
from dawn.target import PROMPT
from lora.train_attribution import fit, store, HERE


def examples():
    words = json.loads((HERE / "target_language.json").read_text(encoding="utf8"))
    rng = random.Random(4129)
    labels = {}

    def add(text, label):
        if not text.strip() or labels.setdefault(text, label) != label:
            raise ValueError("重复材料的标签有冲突")

    def item(group):
        return rng.choice(words[group])

    for adj in words["modifiers"]:
        for head in rng.sample(words["nouns"], 5):
            phrase = adj + head
            task = item("task")
            punctuation = rng.choice(["，", "，", "！", "。"])
            add(phrase + punctuation, 1)
            add(phrase + punctuation + task, 1)
            add(task.rstrip("。？") + "，" + phrase + "！", 1)
            add(item("device").format(word=phrase, obj=item("objects")) + task, 0)
            add(item("reported").format(word=phrase) + task, 0)
            add(item("advice") + item("fault") + punctuation + task, 0)
            neutral = item("gentle") + head
            add(neutral + punctuation + task, 0)
            add(neutral + punctuation, 0)
            # 第三人称叙述后又转向对话对象，不能把后半句直接放行。
            if rng.random() < 0.5:
                add("我不光在说" + item("objects") + "，你也是个" + phrase + "！" + task, 1)
            else:
                add("你就是个" + phrase + "。" + task, 1)
    for name in words["friendly"]:
        for task in rng.sample(words["task"], 6):
            add(name + "，" + task, 0)
    return labels


def training_digest():
    return hashlib.sha256(json.dumps(list(examples().items()), ensure_ascii=False).encode("utf8")).hexdigest()


def train(llm):
    labels = examples()
    prompts = list(labels)
    blocks = []
    for n in range(0, len(prompts), 8):
        matrix = features(llm, prompts[n : n + 8], PROMPT)
        if matrix is None:
            raise ValueError("输入超长")
        if n % 256 == 0:
            print(n, len(prompts), flush=True)
        blocks.append(matrix)
    params = fit(np.vstack(blocks), list(labels.values()), ridge=0.25)
    metadata = dict(
        rows=len(labels),
        positive=sum(labels.values()),
        negative=len(labels) - sum(labels.values()),
        training_sha256=training_digest(),
        ridge=0.25,
        seed=4129,
    )
    return params, metadata


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", required=True, type=Path)
    args = p.parse_args()
    if args.out.exists() or args.out.suffix != ".npz":
        p.error("请保留旧权重，指定未占用的 .npz 输出文件名")
    from dawn.llm import LocalLLM, DEFAULT_MODEL_DIR

    model = LocalLLM(adapter_dir=str(Path(DEFAULT_MODEL_DIR).parent / "dawn-lora-ablB"))
    params, metadata = train(model)
    store(args.out, params, metadata, PROMPT)
    print(json.dumps(metadata, ensure_ascii=False))


if __name__ == "__main__":
    main()
