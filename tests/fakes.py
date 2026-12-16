"""测试用的假模型：不加载任何权重，按预设规则返回文本，并记录收到的消息。"""
import json


class FakeLLM:
    """替代 LocalLLM 的假模型。

    评估请求（系统提示以“你是一个情绪评估器”开头）按 appraisals 队列依次返回 JSON；
    反思请求返回固定自我描述；普通回复返回 "回复<n>"。所有调用记录在 calls 里。
    """

    def __init__(self, appraisals=None):
        """
        :param appraisals: 依次返回的评估字典列表；用完后返回中性评估
        """
        self.appraisals = list(appraisals or [])
        self.calls = []
        self.n = 0

    def generate(self, messages, max_new_tokens=256, temperature=0.7, top_p=0.9, prefix="",
                 banned_words=(), use_adapter=True):
        """按调用类型返回预设文本；带 prefix 时回复以它开头，和真实模型一致。

        banned_words 只记录下来供测试检查，假模型的固定回复里本来就没有这些词。
        """
        self.calls.append({"messages": messages, "max_new_tokens": max_new_tokens,
                           "temperature": temperature, "prefix": prefix,
                           "banned_words": tuple(banned_words), "use_adapter": use_adapter})
        system = messages[0]["content"]
        if system.startswith("你是一个情绪评估器"):
            ap = self.appraisals.pop(0) if self.appraisals else {}
            base = {"valence": 0, "arousal": 0.3, "novelty": 0.3, "hostility": 0, "importance": 0.3}
            base.update(ap)
            return json.dumps(base)
        if "更新后的自我描述" in system:
            if "不要写对方的任何个人信息" in system:
                return "我是一个会倾听的 AI，我想提高回答的简洁度。"
            return "我是一个会倾听的 AI，我了解到对方喜欢聊航天。"
        self.n += 1
        return f"{prefix}回复{self.n}"

    def reply_calls(self):
        """只返回普通回复的调用记录（不含评估和反思）。"""
        return [c for c in self.calls
                if not c["messages"][0]["content"].startswith("你是一个情绪评估器")
                and "更新后的自我描述" not in c["messages"][0]["content"]]
