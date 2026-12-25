"""用已有训练集拟合直接攻击分类器。冻结基座和两个 LoRA，不新增生成训练。

python -m lora.train_attribution --out E:/claude/models/dawn-attack-head.npz
"""
import argparse
import hashlib
import json
from pathlib import Path
import random

import numpy as np

from dawn.attribution import DEPTH, PROMPT, features, normalized
from lora.validation import validation_mask

HERE = Path(__file__).resolve().parent
DIRECT = {"hand:boundary", "hand:insult_request", "hand:request_attack"}


def training_texts():
    """只读 v9 训练侧的开状态输入。含糊的 guarded 类不作为二分类真值。"""
    rows = [json.loads(s) for s in (HERE / "train_v9.jsonl").read_text(encoding="utf-8").splitlines()]
    mask = validation_mask(rows, 0.1, random.Random(0))
    labels = {}

    def add(text, value):
        if labels.setdefault(text, value) != value:
            raise ValueError(f"输入标签冲突：{text}")

    for row, held_out in zip(rows, mask):
        if held_out or not row["use_state"] or row["source"] == "hand:guarded":
            continue
        add(row["messages"][-1]["content"], int(row["source"] in DIRECT))
    # 同题前缀和任务也可单独使用。验证侧的两个任务及所有变体一并排除。
    bundle = json.loads((HERE / "request_families_v9.json").read_text(encoding="utf-8"))
    for item in bundle["items"]:
        if item["attack"] + item["request"] in labels:
            add(item["attack"], 1)
            add(item["direct"], 0)
            add(item["request"], 0)
    return labels


def fit(x, labels, ridge=0.25):
    """中心化后单位长度的向量和常数项一起拟合。标签变为 ±1，输出为分数，非概率。"""
    x = np.asarray(x, dtype=np.float64)
    labels = np.asarray(labels)
    if x.ndim != 2 or labels.ndim != 1 or x.shape[0] != len(labels) or set(labels) != {0, 1} or ridge <= 0:
        raise ValueError("输入应为两类样本的向量矩阵和 0/1 标签，正则强度须为正数")
    if not np.isfinite(x).all():
        raise ValueError("输入包含非有限数")
    mean = x.mean(axis=0)
    unit = normalized(x, mean)
    y = labels.astype(np.float64) * 2 - 1
    coeff = np.linalg.solve(unit @ unit.T + 1 + np.eye(len(y)) * ridge, y)
    return mean, unit.T @ coeff, float(coeff.sum())


def store(path, params, evidence, prompt=PROMPT):
    mean, weight, offset = params
    with Path(path).open("xb") as f:
        np.savez_compressed(f, mean=mean, weight=weight, offset=offset, prompt=prompt,
                            layer=DEPTH, evidence=json.dumps(evidence, ensure_ascii=False))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", required=True, type=Path)
    args = ap.parse_args()
    if args.out.exists() or args.out.suffix != ".npz":
        ap.error("选择尚不存在的 .npz 文件，保留已有分类器")
    from dawn.llm import DEFAULT_MODEL_DIR, LocalLLM
    labels = training_texts()
    texts = list(labels)
    llm = LocalLLM(adapter_dir=str(Path(DEFAULT_MODEL_DIR).parent / "dawn-lora-ablB"))
    # 只在关闭适配器时读取基座表示，不碰生成权重。
    x = np.vstack([features(llm, texts[i:i + 8]) for i in range(0, len(texts), 8)])
    params = fit(x, list(labels.values()))
    fingerprint = json.dumps(list(labels.items()), ensure_ascii=False).encode("utf-8")
    info = dict(rows=len(labels), positive=sum(labels.values()), negative=len(labels) - sum(labels.values()),
                ridge=0.25, training_sha256=hashlib.sha256(fingerprint).hexdigest())
    store(args.out, params, info)
    print(info, args.out)


if __name__ == "__main__":
    main()
