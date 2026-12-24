"""按最后一句分组切分。带有同题改写的扩展集按任务整体切分，不改变旧集的分区。"""
from collections import defaultdict


def validation_mask(examples, fraction, rng):
    """返回与样本同长的验证集掩码。旧数据先按原逻辑洗牌，扩展数据再独立洗牌。"""
    partitions = defaultdict(set)
    assigned = {}
    keys = []
    for row in examples:
        user = row["messages"][-1]["content"]
        if "request_family" in row:
            group = (1, row["request_family"])
        else:
            group = (0, user)
        if assigned.setdefault(user, group) != group:
            raise ValueError(f"同一句输入不能属于不同分组：{user}")
        partitions[group[0]].add(group[1])
        keys.append(group)
    chosen = set()
    for part in sorted(partitions):
        groups = sorted(partitions[part])
        rng.shuffle(groups)
        chosen.update((part, key) for key in groups[:int(len(groups) * fraction)])
    return [key in chosen for key in keys]
