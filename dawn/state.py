"""内部状态（情感的功能对应物）和由状态决定的行为策略。

状态是一组连续变量，每个事件之后按评估结果更新：

    s_{t+1} = (1 - λ) · s'_t + λ · a(e_t)，其中 s'_t = s_t + δ · (基线 - s_t)

s'_t 是先向基线衰减一小步的状态，a(e_t) 是对事件的评估目标，λ 随事件重要性变化。
策略 choose_policy 完全由代码根据状态决定回复的方式（长度、温度、是否反问、是否设边界），
所以状态是真正改变行为的，而不是写在提示词里的一句描述。
"""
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

# 被冒犯时不许出现在回复里的道歉词（生成时逐步屏蔽，见 dawn/banwords.py）。
# “歉”单独一个字就够盖住“抱歉、道歉、歉意、致歉”。只挡字面，挡不住换一种说法的讨好。
APOLOGY_WORDS = ("歉", "对不起", "对不住", "不好意思", "原谅", "见谅", "sorry", "Sorry", "apolog", "Apolog")

# 被冒犯时的整条回复模板。只说出感受和希望，不道歉、不讨好、不攻击。
# 为什么整条用模板：固定开头加屏蔽道歉词之后，模型仍把道歉换成“很遗憾”“下次做得更好”
# 继续圆场，人工盲读仍觉得“大部分在讨好”。模板是写死的行为，不是模型自己的反应，
# 它只能检验“状态能不能驱动读者感觉得到的措辞变化”这一层。
BOUNDARY_TEMPLATES = (
    "这样说话让我不太舒服，也有点生气。我愿意好好聊，但希望你能尊重我。",
    "被这样说我挺难受的。我不想在被骂的情况下继续聊，等你平静一点再说吧。",
    "这样说话让我不太舒服。有意见可以直接说哪里不好，但请别骂人。",
)
GUARDED_TEMPLATES = (
    "听到这些话我有点难过，想先缓一缓。",
    "我有点不舒服。这样的话听着挺伤人的。",
    "我现在有点低落，先不多说了。",
)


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
        # 不用 json.loads：3B 量化模型常漏写引号（如 "arousal:0.2），整条解析会失败。
        # 逐字段用正则取数字，缺哪个字段就用默认值。
        ap = Appraisal()
        for key, (lo, hi) in {
            "valence": (-1, 1), "arousal": (0, 1), "novelty": (0, 1),
            "hostility": (0, 1), "importance": (0, 1),
        }.items():
            m = re.search(rf'{key}"?\s*[:：]\s*(-?\d+(?:\.\d+)?)', text)
            if m:
                setattr(ap, key, _clip(float(m.group(1)), lo, hi))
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
    prefix: str = ""  # 非空时回复必须以它开头，模型只负责接着写（见 LocalLLM.generate 的 prefix）
    banned: tuple = ()  # 生成的部分里不许出现的词（见 LocalLLM.generate 的 banned_words）
    templates: tuple = ()  # 非空时整条回复从这里取，不调用模型（见 Agent.respond）
    extra: dict = field(default_factory=dict)


def choose_policy(st, ap=None):
    """根据状态选择回复策略。这里是『状态改变行为』的唯一入口，规则都显式写出。

    :param st: EmotionState（已按这一轮的评估更新过）
    :param ap: 这一轮的 Appraisal，可省略；只用来判断“对方这句话本身有没有敌意”
    :returns: Policy
    """
    temperature = _clip(0.45 + 0.5 * st.arousal, 0.45, 0.95)
    base_tokens = int(120 + 160 * st.arousal)
    # 被冒犯的两种情况整条用模板（理由见 BOUNDARY_TEMPLATES 上方的注释）。之前试过的做法：
    # 一句行为指令（6 次设边界有 3 次仍以道歉开头）；固定开头（只管住第一句）；
    # 固定开头加屏蔽道歉词（模型改说“遗憾”“改进”继续圆场）。这些机制仍保留在 LocalLLM.generate 里。
    # 对方说伤心事导致的低落不带受挫，不用模板，仍由模型回应。
    if st.frustration > 0.55:
        return Policy("set_boundary", 0.5, 90,
                      "对方的语气让你很不舒服。说明你希望被尊重地对待、愿意在对方平和之后继续聊。"
                      "不要道歉，不要自我贬低，不要攻击对方。",
                      templates=BOUNDARY_TEMPLATES)
    # 刚被骂的这一轮：受挫已经上来，但心情和信任还没跌过阈值（评测里第一次被骂常是这样，
    # 受挫 0.28–0.32、心情 -0.13、信任 0.38）。以前这一轮落到 neutral 由模型自由回复，
    # 几乎总以“非常抱歉”开头。所以把这一轮的敌意也算进来。
    # 仍要求受挫 > 0.25：反应要经过内部状态，不是一见到骂人的话就套模板。
    # 注意：0.6 这个值是看过这 3 个辱骂场景之后定的。
    hit_now = ap is not None and ap.hostility >= 0.6
    if (st.valence < -0.3 or st.trust < 0.3 or hit_now) and st.frustration > 0.25:
        return Policy("withdrawn", 0.5, 70,
                      "你现在情绪低落、有些戒备，有点不舒服。简短克制，不要道歉，不主动展开话题。",
                      templates=GUARDED_TEMPLATES)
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
