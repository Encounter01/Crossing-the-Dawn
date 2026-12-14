# -*- coding: utf-8 -*-
"""
神经元专家对照实验（最小版）

要回答的两个问题：
  1. 稀疏激活：一个很大的“神经元专家池”，每个字只调用其中很少几个，
     能不能赢过一个计算量相同的普通（稠密）前馈层？
  2. 局部训练：每一层只管自己的目标、层与层之间不传梯度，再叠起来用，
     和整体一起训练（反向传播）相比差多少？

三种跑法（数据、步数、注意力部分完全相同，只有前馈层和训练方式不同）：
  python train.py --mode dense              普通小模型，对照组
  python train.py --mode experts            神经元专家，整体训练
  python train.py --mode experts --local    神经元专家，逐层局部训练

对照组的前馈层宽度会自动调到和专家层“每个字的计算量”相同，所以比较是公平的。

数据：把任意一个文本文件（建议 1 MB 以上，中文英文都行）放到本文件旁边，命名为 data.txt。
结果：每次跑完在 results.csv 里追加一行。看“验证困惑度”，越低越好。
"""
import argparse
import csv
import math
import os
import sys
import time

import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))


# ----------------------------------------------------------------------------
# 数据：按“字”切分，前 90% 训练，后 10% 验证
# ----------------------------------------------------------------------------
def load_data(path):
    if not os.path.exists(path):
        sys.exit("找不到数据文件：%s\n请放一个文本文件（建议 1 MB 以上）到这个位置。" % path)
    raw = open(path, "rb").read()
    text = None
    for enc in ("utf-8", "gbk"):
        try:
            text = raw.decode(enc)
            break
        except UnicodeDecodeError:
            continue
    if text is None:
        sys.exit("数据文件既不是 UTF-8 也不是 GBK 编码，请另存为 UTF-8。")
    if len(text) < 20000:
        sys.exit("数据太少（%d 个字），至少需要 2 万字，建议 100 万字以上。" % len(text))
    chars = sorted(set(text))
    stoi = {c: i for i, c in enumerate(chars)}
    data = torch.tensor([stoi[c] for c in text], dtype=torch.long)
    n = int(0.9 * len(data))
    return data[:n], data[n:], len(chars)


def get_batch(data, batch, block, device, gen):
    ix = torch.randint(len(data) - block - 1, (batch,), generator=gen).tolist()
    x = torch.stack([data[i:i + block] for i in ix])
    y = torch.stack([data[i + 1:i + block + 1] for i in ix])
    return x.to(device), y.to(device)


# ----------------------------------------------------------------------------
# 模型部件
# ----------------------------------------------------------------------------
class Attention(nn.Module):
    """标准的因果自注意力，三种跑法里完全相同。"""

    def __init__(self, d, n_head):
        super().__init__()
        self.n_head = n_head
        self.qkv = nn.Linear(d, 3 * d, bias=False)
        self.proj = nn.Linear(d, d, bias=False)

    def forward(self, x):
        B, T, C = x.shape
        qkv = self.qkv(x).view(B, T, 3, self.n_head, C // self.n_head)
        q, k, v = qkv.permute(2, 0, 3, 1, 4)  # 各为 (B, 头数, T, C/头数)
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        return self.proj(y.transpose(1, 2).reshape(B, T, C))


class DenseFFN(nn.Module):
    """普通前馈层：hidden 个神经元，每个字全部都算。"""

    def __init__(self, d, hidden):
        super().__init__()
        self.up = nn.Linear(d, hidden)
        self.down = nn.Linear(hidden, d)

    def forward(self, x):
        return self.down(F.gelu(self.up(x)))


class NeuronExperts(nn.Module):
    """
    神经元专家层。

    池子里有 n_side * n_side 个专家，每个专家就是一个神经元：
        一个“输入方向” u 和一个“输出方向” v。
    每个字只挑出 heads * topk 个专家来算，其余专家不参与计算、也不更新。

    怎么挑（乘积键检索，避免给全部专家逐个打分）：
        把查询向量切成两半，分别和两组各 n_side 个“半键”打分，
        每组留下得分最高的 topk 个，两两组合成 topk * topk 个候选，
        再从候选里留下总分最高的 topk 个。
    """

    def __init__(self, d, n_side, heads, topk, d_key):
        super().__init__()
        self.n_side, self.heads, self.topk, self.half = n_side, heads, topk, d_key // 2
        self.query = nn.Linear(d, heads * d_key)
        self.keys1 = nn.Parameter(torch.randn(heads, n_side, self.half) / math.sqrt(self.half))
        self.keys2 = nn.Parameter(torch.randn(heads, n_side, self.half) / math.sqrt(self.half))
        self.U = nn.Embedding(n_side * n_side, d)  # 每个专家的输入方向
        self.V = nn.Embedding(n_side * n_side, d)  # 每个专家的输出方向
        nn.init.normal_(self.U.weight, std=d ** -0.5)
        nn.init.normal_(self.V.weight, std=d ** -0.5)

    def forward(self, x):
        B, T, d = x.shape
        H, k, n = self.heads, self.topk, self.n_side
        q = self.query(x).view(B, T, H, 2, self.half)
        s1 = torch.einsum("bthc,hnc->bthn", q[..., 0, :], self.keys1)  # (B,T,H,n)
        s2 = torch.einsum("bthc,hnc->bthn", q[..., 1, :], self.keys2)
        v1, i1 = s1.topk(k, dim=-1)
        v2, i2 = s2.topk(k, dim=-1)
        score = (v1.unsqueeze(-1) + v2.unsqueeze(-2)).flatten(-2)       # (B,T,H,k*k)
        index = (i1.unsqueeze(-1) * n + i2.unsqueeze(-2)).flatten(-2)
        score, pos = score.topk(k, dim=-1)                              # (B,T,H,k)
        index = index.gather(-1, pos)
        gate = F.softmax(score, dim=-1)                                 # 每个被选中专家的权重

        index = index.reshape(B * T, H * k)
        gate = gate.reshape(B * T, H * k)
        u = self.U(index)                                               # (B*T, H*k, d)
        act = F.gelu(torch.bmm(u, x.reshape(B * T, d, 1)).squeeze(-1))  # 每个专家的激活值
        out = F.embedding_bag(index, self.V.weight, per_sample_weights=act * gate, mode="sum")
        return out.view(B, T, d)


class Block(nn.Module):
    def __init__(self, a):
        super().__init__()
        d = a.d_model
        self.ln1 = nn.LayerNorm(d)
        self.attn = Attention(d, a.attn_heads)
        self.ln2 = nn.LayerNorm(d)
        if a.mode == "experts":
            self.ffn = NeuronExperts(d, a.n_side, a.heads, a.topk, a.d_key)
        else:
            self.ffn = DenseFFN(d, a.hidden)

    def forward(self, x):
        x = x + self.attn(self.ln1(x))
        return x + self.ffn(self.ln2(x))


class Model(nn.Module):
    def __init__(self, a, vocab):
        super().__init__()
        self.local = a.local
        self.tok = nn.Embedding(vocab, a.d_model)
        self.pos = nn.Embedding(a.block, a.d_model)
        self.blocks = nn.ModuleList([Block(a) for _ in range(a.layers)])
        self.ln_f = nn.LayerNorm(a.d_model)
        self.head = nn.Linear(a.d_model, vocab, bias=False)

    def predict_loss(self, x, targets):
        logits = self.head(self.ln_f(x))
        return F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1))

    def forward(self, idx, targets):
        """返回（用来训练的损失，最后一层的损失）。"""
        T = idx.shape[1]
        x = self.tok(idx) + self.pos(torch.arange(T, device=idx.device))
        local_losses = []
        for i, blk in enumerate(self.blocks):
            if self.local and i > 0:
                x = x.detach()  # 切断梯度：这一层的误差不再传回前面的层
            x = blk(x)
            if self.local:
                local_losses.append(self.predict_loss(x, targets))  # 每层各自预测下一个字
        if self.local:
            return sum(local_losses), local_losses[-1]
        final = self.predict_loss(x, targets)
        return final, final


# ----------------------------------------------------------------------------
# 计算量估算（只算前馈层；注意力部分三种跑法相同）
# ----------------------------------------------------------------------------
def experts_cost(a):
    """专家层处理一个字大约要做多少次乘法：生成查询 + 给半键打分 + 计算被选中的专家。"""
    d = a.d_model
    return d * a.heads * a.d_key + a.heads * 2 * a.n_side * (a.d_key // 2) + 2 * d * a.heads * a.topk


def dense_cost(a):
    return 2 * a.d_model * a.hidden


@torch.no_grad()
def evaluate(model, data, a, device):
    model.eval()
    gen = torch.Generator().manual_seed(1234)  # 每次都用同一批验证数据，方便互相比较
    total = 0.0
    for _ in range(a.eval_batches):
        x, y = get_batch(data, a.batch, a.block, device, gen)
        total += model(x, y)[1].item()
    model.train()
    return total / a.eval_batches


def main():
    p = argparse.ArgumentParser(description="神经元专家对照实验")
    p.add_argument("--mode", choices=["dense", "experts"], default="dense")
    p.add_argument("--local", action="store_true", help="逐层局部训练（层与层之间不传梯度）")
    p.add_argument("--hidden", type=int, default=0, help="普通前馈层的宽度；0 表示自动调到和专家层计算量相同")
    p.add_argument("--n-side", type=int, default=64, help="专家池大小 = n_side 的平方")
    p.add_argument("--heads", type=int, default=8, help="检索头数")
    p.add_argument("--topk", type=int, default=16, help="每个头选几个专家")
    p.add_argument("--d-key", type=int, default=32, help="每个头的查询向量长度（偶数）")
    p.add_argument("--d-model", type=int, default=128)
    p.add_argument("--layers", type=int, default=4)
    p.add_argument("--attn-heads", type=int, default=4)
    p.add_argument("--block", type=int, default=128, help="一次看多少个字")
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--steps", type=int, default=3000)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--eval-every", type=int, default=250)
    p.add_argument("--eval-batches", type=int, default=20)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--data", default=os.path.join(HERE, "data.txt"))
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = p.parse_args()

    if a.topk > a.n_side:
        sys.exit("--topk 不能大于 --n-side")
    if a.d_key % 2:
        sys.exit("--d-key 必须是偶数")
    if a.d_model % a.attn_heads:
        sys.exit("--d-model 必须能被 --attn-heads 整除")
    if a.mode == "dense" and a.hidden <= 0:
        a.hidden = max(1, round(experts_cost(a) / (2 * a.d_model)))

    try:
        sys.stdout.reconfigure(errors="replace")
    except Exception:
        pass

    torch.manual_seed(a.seed)
    train_data, val_data, vocab = load_data(a.data)
    model = Model(a, vocab).to(a.device)
    n_params = sum(t.numel() for t in model.parameters())

    if a.mode == "experts":
        pool, active, cost = a.n_side ** 2, a.heads * a.topk, experts_cost(a)
        label = "experts(%d选%d)" % (pool, active)
    else:
        pool, active, cost = a.hidden, a.hidden, dense_cost(a)
        label = "dense(%d)" % a.hidden
    if a.local:
        label += "+local"

    print("跑法: %s | 设备: %s | 字表大小: %d | 训练数据: %d 字" % (label, a.device, vocab, len(train_data)))
    print("总参数量: %.2f M | 每层神经元总数: %d | 每个字实际用到: %d | 前馈层每个字约 %d 次乘法"
          % (n_params / 1e6, pool, active, cost))

    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.01)
    warmup = min(100, a.steps)
    gen = torch.Generator().manual_seed(a.seed)
    start = time.time()
    val = float("nan")
    for step in range(1, a.steps + 1):
        if step <= warmup:
            lr = a.lr * step / warmup
        else:
            lr = a.lr * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * (step - warmup) / max(1, a.steps - warmup))))
        for g in opt.param_groups:
            g["lr"] = lr

        x, y = get_batch(train_data, a.batch, a.block, a.device, gen)
        loss, last = model(x, y)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

        if step % a.eval_every == 0 or step == a.steps:
            val = evaluate(model, val_data, a, a.device)
            print("第 %5d 步 | 训练损失 %.4f | 验证损失 %.4f | 验证困惑度 %8.3f | 已用 %.0f 秒"
                  % (step, last.item(), val, math.exp(val), time.time() - start))

    seconds = time.time() - start
    out = os.path.join(HERE, "results.csv")
    new = not os.path.exists(out)
    with open(out, "a", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        if new:
            w.writerow(["跑法", "总参数量(M)", "每层神经元总数", "每个字用到的神经元", "前馈层每字乘法次数",
                        "步数", "验证损失", "验证困惑度", "用时(秒)"])
        w.writerow([label, "%.2f" % (n_params / 1e6), pool, active, cost, a.steps,
                    "%.4f" % val, "%.3f" % math.exp(val), "%.0f" % seconds])
    print("完成。结果已追加到 %s" % out)


if __name__ == "__main__":
    main()
