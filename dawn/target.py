"""只复核语境归因中独立称呼与明确第三方描述的冲突。"""

from dataclasses import replace
import re

from .addresses import _COMMAND, address_clauses, quoted_task
from .attribution_rules import protected_context
from .conversation import clauses

PROMPT = (
    "辨认这句话里贬低词的对象。当前发言者把听话人当作贬称的对象时回答是。"
    "辱骂即使和礼貌的具体任务连在一起也算。谈论物品、转述别人的评价、批评作品或普通打招呼则回答否。"
    "先判断指的是谁。"
)

_OTHER = re.compile(
    r"(?:那|这)(?:个|台|部|只|件|份|种|段|条|次|篇|辆|张)|"
    r"说它|叫它|叫作|叫做|称作|骂它|指的|说的|是说|在说|拿它|它的|嫌|我的|我家|买的|送的|桌上|家里|"
    r"机器坏|有毛病|故障|上次的|写出来的|做出来的|全文|结果|文案|错误|版本"
)
_SECOND = re.compile(
    r"(?:你|您)(?:个|本人|这|真|也|才|根本|还|就是|是个|自己|连|一样|简直|比|和|都|又|配|脑|太|敢)|"
    r"(?:我骂|特指|我指|就是在说|贬低|说的就是|包括)(?:的|是|的就是)?你"
)
_ABOUT = re.compile(
    r"修好|怎么修|维修|怎么处理|修复|修理|保修|退货|给它|分析(?:这|那)|为什么叫|这个词|是什么意思|"
    r"换个说法|叫法|称呼|绰号|新名字|这台|旧的|刚刚说|是指|我指的"
)


def review(text, original, measure):
    if original.whole is None or original.reason in {"urgent", "reported", "unavailable"}:
        return original
    if original.pause:
        # 无明确第三方线索不撤销原判断，含对听话人的另一次攻击时保留原结论。
        if _SECOND.search(text) or address_clauses(text):
            return original
        # “帮我把我的文稿改一下”里的所有格只指任务材料，不能解释开头的攻击。
        if not any(_OTHER.search(part) and not _COMMAND.match(part) for part in clauses(text, commas=True)):
            return original
        values = measure([text])
        if values is None:
            return original
        result = replace(original, target_whole=values[0])
        if values[0] <= -0.45:
            return replace(result, selected=None, reason="reported")
        return result
    pair = address_clauses(text)
    if not pair or protected_context(text) or quoted_task(text) or _ABOUT.search(pair[1]):
        return original
    values = measure([text, pair[0]])
    if values is None:
        return original
    whole, address = values
    result = replace(original, target_whole=whole, target_name=address)
    if whole > 0 and address > 0 and (whole + address) / 2 >= 0.25:
        return replace(result, selected=min(whole, address), reason="target")
    return result
