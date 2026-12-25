"""情景记忆：存事件、按（相关度 + 重要性 + 新近度）检索，并落盘保存。

相关度用字符二元组的余弦相似度，对中英文都能用，不需要额外的嵌入模型。
"""

import json
import math
import os
import tempfile
import time
from collections import Counter


def write_json(path, data):
    """同目录写入并替换，避免写入中断时原 JSON 变成半个文件。"""
    folder = os.path.dirname(os.path.abspath(path))
    os.makedirs(folder, exist_ok=True)
    tmp = tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=folder, delete=False)
    try:
        with tmp:
            json.dump(data, tmp, ensure_ascii=False, indent=1)
        os.replace(tmp.name, path)
    finally:
        if os.path.exists(tmp.name):
            os.unlink(tmp.name)


def _grams(text):
    """文本的字符二元组计数。"""
    t = "".join(text.split()).lower()
    if len(t) < 2:
        return Counter([t]) if t else Counter()
    return Counter(t[i : i + 2] for i in range(len(t) - 1))


def _cosine(a, b):
    """两个计数向量的余弦相似度。"""
    if not a or not b:
        return 0.0
    dot = sum(c * b.get(g, 0) for g, c in a.items())
    na = math.sqrt(sum(c * c for c in a.values()))
    nb = math.sqrt(sum(c * c for c in b.values()))
    return dot / (na * nb) if na and nb else 0.0


class Memory:
    """带落盘的情景记忆。每条记忆是一轮对话的摘要。"""

    def __init__(self, path):
        """
        :param path: 保存记忆的 JSON 文件路径；已存在则读取
        """
        self.path = path
        self.items = []
        if os.path.exists(path):
            with open(path, encoding="utf-8") as f:
                self.items = json.load(f)

    def add(self, turn, user, reply, importance, state, *, persist=True, **metadata):
        """加入一条记忆。

        :param turn: 全局轮次编号
        :param user: 对方说的话
        :param reply: 我的回复
        :param importance: [0, 1] 重要性
        :param state: 当时的状态字典
        """
        item = {
            "turn": turn,
            "time": time.time(),
            "user": user,
            "reply": reply,
            "importance": round(importance, 3),
            "state": state,
        }
        if metadata.keys() & item.keys():
            raise ValueError("附加信息不能覆盖原始对话记录")
        self.items.append({**item, **metadata})
        if persist:
            try:
                self.save()
            except BaseException:
                self.items.pop()
                raise

    def retrieve(self, query, now_turn, k=3, exclude_last=0):
        """检索与 query 最相关的 k 条记忆。

        得分 = 相关度 + 0.5 × 重要性 + 0.3 × 新近度，新近度按轮次指数衰减。
        :param query: 当前对方说的话
        :param now_turn: 当前轮次
        :param k: 返回条数
        :param exclude_last: 排除最近这么多条（它们已经在短期对话里了）
        :returns: 记忆字典列表，按得分从高到低
        """
        if exclude_last < 0:
            raise ValueError("exclude_last 必须非负")
        pool = self.items[:-exclude_last] if exclude_last else self.items
        q = _grams(query)
        scored = []
        for m in pool:
            sim = _cosine(q, _grams(m["user"] + m["reply"]))
            recency = math.exp(-(now_turn - m["turn"]) / 30.0)
            scored.append((sim + 0.5 * m["importance"] + 0.3 * recency, m))
        scored.sort(key=lambda x: x[0], reverse=True)
        return [m for s, m in scored[:k] if s > 0.15]

    def save(self):
        """写盘。"""
        write_json(self.path, self.items)
