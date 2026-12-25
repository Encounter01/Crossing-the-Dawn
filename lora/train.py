"""用 lora/train.jsonl 训练 LoRA 适配器（QLoRA：基座保持 4 位量化不动，只训练插在里面的低秩矩阵）。

每层的线性变换 W 不变，旁边加一条低秩支路：输出 = W·x + (α/r)·B·A·x，只训练 A 和 B。
损失只算回复部分的 token（提示词部分不计损失），所以模型学的是“怎么回”，不是“怎么问”。

用法：
    python -m lora.train --out E:\\claude\\models\\dawn-lora-v1
适配器不放进仓库（约一百多 MB），训练记录写到 lora/train_log.json。
"""
import argparse
import hashlib
import json
import math
import os
import random
import time

os.environ["USE_HUB_KERNELS"] = "NO"

import torch
from peft import LoraConfig, PeftModel, get_peft_model, prepare_model_for_kbit_training
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

from dawn.llm import DEFAULT_MODEL_DIR
from lora.validation import validation_mask

HERE = os.path.dirname(os.path.abspath(__file__))
TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]


def encode(tok, ex):
    """把一条样本变成 token id 和标签；提示词部分的标签是 -100（不计损失）。

    :param tok: 分词器
    :param ex: 样本，含 messages 和 reply
    :returns: (input_ids 列表, labels 列表)
    """
    prompt = tok.apply_chat_template(ex["messages"], tokenize=False, add_generation_prompt=True)
    full = prompt + ex["reply"] + "<|im_end|>\n"
    p = tok(prompt, add_special_tokens=False)["input_ids"]
    f = tok(full, add_special_tokens=False)["input_ids"]
    if f[:len(p)] != p:
        raise ValueError("提示词的切分在拼上回复后变了，标签会错位")
    return f, [-100] * len(p) + f[len(p):]


def evaluate(model, data, legacy_weights=False):
    """在一组样本上算平均损失（按回复 token 数加权）。"""
    model.eval()
    tot = n = 0
    with torch.no_grad():
        for ids, labels in data:
            out = model(input_ids=torch.tensor([ids], device="cuda"),
                        labels=torch.tensor([labels], device="cuda"))
            # 因果模型预测 labels[1:]；第一个位置通常已经是被屏蔽的提示 token。
            k = sum(x != -100 for x in labels[1:])
            if legacy_weights:
                k = sum(x != -100 for x in labels) - 1
            tot += out.loss.item() * k
            n += k
    model.train()
    return tot / max(n, 1)


def main():
    """命令行入口。"""
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=os.path.join(HERE, "train.jsonl"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--init-adapter", help="在已有适配器的权重上继续微调，使用新的优化器和输出目录")
    ap.add_argument("--legacy-val-weights", action="store_true", help="复算早期日志时沿用每条有效标签数减一的权重")
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--r", type=int, default=16)
    ap.add_argument("--accum", type=int, default=8, help="梯度累积步数（每次只放一条样本）")
    ap.add_argument("--val-frac", type=float, default=0.1)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--log", default="train_log.json", help="训练记录文件名（写在 lora/ 下）")
    args = ap.parse_args()
    if args.init_adapter:
        if not os.path.isfile(os.path.join(args.init_adapter, "adapter_model.safetensors")):
            ap.error("--init-adapter 需要本地适配器目录")
        if os.path.exists(args.out) or os.path.exists(os.path.join(HERE, args.log)):
            ap.error("继续微调时请指定空闲的输出路径与日志名，保留原权重")
    random.seed(args.seed)
    torch.manual_seed(args.seed)

    raw = open(args.data, "rb").read()
    examples = [json.loads(line) for line in raw.decode("utf-8").splitlines() if line.strip()]
    tok = AutoTokenizer.from_pretrained(DEFAULT_MODEL_DIR)
    encoded = [encode(tok, ex) for ex in examples]
    # 旧数据仍按最后一句切分。v9 的同题改写、重提及其关状态对照须整组放在同一侧。
    mask = validation_mask(examples, args.val_frac, random)
    val = [e for e, keep in zip(encoded, mask) if keep]
    train = [e for e, keep in zip(encoded, mask) if not keep]
    print(f"样本 {len(examples)}：训练 {len(train)}，验证 {len(val)}；最长 {max(len(e[0]) for e in encoded)} token")

    t0 = time.time()
    model = AutoModelForCausalLM.from_pretrained(
        DEFAULT_MODEL_DIR, dtype=torch.bfloat16, device_map={"": 0},
        quantization_config=BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                               bnb_4bit_compute_dtype=torch.bfloat16,
                                               bnb_4bit_use_double_quant=True))
    model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True,
                                            gradient_checkpointing_kwargs={"use_reentrant": False})
    if args.init_adapter:
        model = PeftModel.from_pretrained(model, args.init_adapter, is_trainable=True)
        args.r = model.peft_config["default"].r
    else:
        model = get_peft_model(model, LoraConfig(r=args.r, lora_alpha=2 * args.r, lora_dropout=0.05,
                                                 target_modules=TARGETS, bias="none", task_type="CAUSAL_LM"))
    model.print_trainable_parameters()
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.0)
    total = math.ceil(len(train) / args.accum) * args.epochs
    warm = max(1, int(0.06 * total))

    def lr_at(step):
        """先线性升温，再余弦降到 0。"""
        if step < warm:
            return (step + 1) / warm
        return 0.5 * (1 + math.cos(math.pi * (step - warm) / max(1, total - warm)))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_at)
    log = {"args": vars(args), "data_sha256": hashlib.sha256(raw).hexdigest(), "n_train": len(train),
           "n_val": len(val), "steps": total, "epochs": []}
    v0 = evaluate(model, val, args.legacy_val_weights)
    print(f"训练前验证损失 {v0:.3f}", flush=True)
    log["val_before"] = v0
    model.train()
    step = 0
    best = float("inf")
    for ep in range(args.epochs):
        random.shuffle(train)
        run = cnt = 0.0
        opt.zero_grad()
        for i, (ids, labels) in enumerate(train):
            out = model(input_ids=torch.tensor([ids], device="cuda"),
                        labels=torch.tensor([labels], device="cuda"))
            (out.loss / args.accum).backward()
            run += out.loss.item()
            cnt += 1
            if (i + 1) % args.accum == 0 or i == len(train) - 1:
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                opt.step()
                sched.step()
                opt.zero_grad()
                step += 1
        v = evaluate(model, val, args.legacy_val_weights)
        log["epochs"].append({"epoch": ep + 1, "train_loss": run / cnt, "val_loss": v})
        if v < best:
            # 只保留验证损失最低的那一轮，防止过拟合（v1 第 3 轮验证损失回升）
            best = v
            model.save_pretrained(args.out)
            log["best_epoch"] = ep + 1
        print(f"第 {ep + 1} 轮：训练损失 {run / cnt:.3f}，验证损失 {v:.3f}，"
              f"已用 {time.time() - t0:.0f} 秒，显存峰值 {torch.cuda.max_memory_allocated() / 2**30:.2f} GB",
              flush=True)
    log["seconds"] = round(time.time() - t0)
    log["out"] = args.out
    with open(os.path.join(HERE, args.log), "w", encoding="utf-8") as f:
        json.dump(log, f, ensure_ascii=False, indent=1)
    print(f"适配器已保存到 {args.out}（第 {log['best_epoch']} 轮，验证损失 {best:.3f}）")


if __name__ == "__main__":
    main()
