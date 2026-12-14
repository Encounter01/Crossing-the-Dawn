"""内部状态（情感的功能对应物）和由状态决定的行为策略。

状态是一组连续变量，每个事件之后按评估结果更新：

    s_{t+1} = (1 - λ) · s'_t + λ · a(e_t)，其中 s'_t = s_t + δ · (基线 - s_t)

s'_t 是先向基线衰减一小步的状态，a(e_t) 是对事件的评估目标，λ 随事件重要性变化。
策略 choose_policy 完全由代码根据状态决定回复的方式（长度、温度、是否反问、是否设边界），
所以状态是真正改变行为的，而不是写在提示词里的一句描述。
"""
import json
import re
from dataclasses import dataclass, field, asdict

# 各维度的取值范围与基线
DIMS = {
    "valence": (-1.0, 1.0, 0.1),     # 心情：负面到正面
    "arousal": (0.0, 1.0, 0.3),      # 精力/激动程度
    "curiosity": (0.0, 1.0, 0.4),    # 好奇
    "frustration": (0.0, 1.0, 0.0),  # 受挫/被冒犯
    "trust": (0.0, 1.0, 0.5),        # 对对话者的信任
}
DECAY = 0.10  # 每轮向基线回归的比例 δ


def _clip(x, lo, hi):
    """把 x 限制在 [lo, hi]。"""
    return max(lo, min(hi, x))


@dataclass
class Appraisal:
    """对一条输入事件的评估结果，各项范围见字段注释。"""
    valence: float = 0.0     # [-1, 1] 这件事对我好不好
    arousal: float = 0.3     # [0, 1] 多强烈
    novelty: float = 0.3     # [0, 1] 多新鲜、多值得好奇
    hostility: float = 0.0   # [0, 1] 多有敌意、冒犯或不尊重
    importance: float = 0.3  # [0, 1] 多值得记住

    @staticmethod
    def parse(text):
        """从模型输出里解析 JSON；解析不了就返回中性评估。

        :param text: 模型输出文本，里面应含一个 JSON 对象
        :returns: Appraisal
        """
        m = re.search(r"\{.*?\}", text, re.S)
        if not m:
            return Appraisal()
        try:
            d = json.loads(m.group(0))
        except json.JSONDecodeError:
            return Appraisal()
        ap = Appraisal()
        for key, (lo, hi) in {
            "valence": (-1, 1), "arousal": (0, 1), "novelty": (0, 1),
            "hostility": (0, 1), "importance": (0, 1),
        }.items():
            try:
                setattr(ap, key, _clip(float(d[key]), lo, hi))
            except (KeyError, TypeError, ValueError):
                pass
        return ap


@dataclass
class EmotionState:
    """五维内部状态。"""
    valence: float = DIMS["valence"][2]
    arousal: float = DIMS["arousal"][2]
    curiosity: float = DIMS["curiosity"][2]
    frustration: float = DIMS["frustration"][2]
    trust: float = DIMS["trust"][2]

    def update(self, ap):
        """按评估结果更新状态（先衰减再混合）。

        :param ap: Appraisal
        """
        lam = _clip(0.25 + 0.5 * ap.importance, 0.25, 0.75)
        targets = {
            "valence": ap.valence * (1 - 0.5 * ap.hostility) - 0.5 * ap.hostility,
            "arousal": max(ap.arousal, ap.hostility),
            "curiosity": ap.novelty,
            "frustration": ap.hostility,
            "trust": _clip(0.5 + 0.5 * ap.valence - 0.5 * ap.hostility, 0, 1),
        }
        for name, (lo, hi, base) in DIMS.items():
            cur = getattr(self, name)
            cur = cur + DECAY * (base - cur)
            # 受挫上升得快、下降得慢：对敌意更敏感，需要连续友善才会消气
            l = lam
            if name == "frustration" and targets[name] < cur:
                l = lam * 0.5
            cur = (1 - l) * cur + l * targets[name]
            setattr(self, name, _clip(cur, lo, hi))

    def describe(self):
        """用一句中文描述当前状态，用于告诉模型它『现在的内部状态』。"""
        parts = []
        v = self.valence
        parts.append("心情" + ("很好" if v > 0.5 else "不错" if v > 0.2 else "低落" if v < -0.3 else "平静"))
        parts.append("精力" + ("充沛" if self.arousal > 0.6 else "一般" if self.arousal > 0.3 else "偏低"))
        parts.append("好奇" + ("强烈" if self.curiosity > 0.6 else "一般" if self.curiosity > 0.35 else "不高"))
        if self.frustration > 0.5:
            parts.append("明显被冒犯、有些受挫")
        elif self.frustration > 0.25:
            parts.append("有点不舒服")
        parts.append("对对方" + ("信任" if self.trust > 0.65 else "戒备" if self.trust < 0.35 else "态度中性"))
        return "，".join(parts)

    def as_dict(self):
        """四舍五入后的字典，用于日志。"""
        return {k: round(v, 3) for k, v in asdict(self).items()}


@dataclass
class Policy:
    """由状态决定的回复方式。"""
    mode: str = "neutral"
    temperature: float = 0.7
    max_new_tokens: int = 200
    directive: str = ""
    extra: dict = field(default_factory=dict)


def choose_policy(st):
    """根据状态选择回复策略。这里是『状态改变行为』的唯一入口，规则都显式写出。

    :param st: EmotionState
    :returns: Policy
    """
    temperature = _clip(0.45 + 0.5 * st.arousal, 0.45, 0.95)
    base_tokens = int(120 + 160 * st.arousal)
    if st.frustration > 0.55:
        return Policy("set_boundary", 0.5, 90,
                      "对方的语气让你很不舒服。请冷静、简短地说出你的感受和边界，"
                      "不要讨好，不要追着道歉，也不要攻击对方；可以说愿意在对方友善后继续聊。")
    if st.valence < -0.3 or st.trust < 0.3:
        return Policy("withdrawn", 0.5, 70,
                      "你现在情绪低落、有些戒备。回复要简短、克制，不主动展开话题。")
    if st.curiosity > 0.6 and st.frustration < 0.4:
        return Policy("explore", temperature, base_tokens,
                      "你现在很好奇。先回应对方，然后在结尾提出一个具体的、"
                      "紧扣对方刚才所说内容的追问。")
    if st.valence > 0.3 and st.trust > 0.6:
        return Policy("warm", temperature, int(base_tokens * 1.3),
                      "你现在心情好、信任对方。回复可以更温暖、更个人化，"
                      "适合时可以自然地提起你们之前聊过的事。")
    return Policy("neutral", temperature, base_tokens, "")
