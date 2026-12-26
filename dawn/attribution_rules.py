"""整句与分句的归因。分句不能脱离转述、撤回或写作上下文。"""

import re
from dataclasses import dataclass

from .conversation import clauses

# 语境保护只用来阻止孤立分句推翻完整语义，不能豁免同一条里后来又发起的人身攻击。
_REPORTED = re.compile(
    r"台词|原话|举例|举个例|引文|对白|原句|引用|录音|原文|转述|"
    r"(?:他|她|同事|朋友|网友|领导|有人|同学|老师|(?<!小)学生|经理|客户|孩子)"
    r"(?:刚才|刚刚|曾经|也|居然|竟然|直接|以前|老是|总是|在.{1,5})?(?:对我|向我|冲我|给我|跟我|往我.{1,5})?"
    r"(?:大声|突然|当面)?(?:骂|喊|说|写(?:道|了|给我)|发(?:来|给我)|吼|叫|问|嘲笑)|"
    r"(?:这|上|前)(?:一|两|三|几)?(?:句|行|段|面).{0,12}(?:改写|改成|解释|意思|语气|文明|礼貌|翻译|表达|什么|委婉|失礼)|"
    r"(?:对不起|抱歉|不应该|不该|我错了|我不对|道歉|不好意思|收回|撤回|是我.{0,6}不对)|"
    r"(?:自己|别人|同事|朋友|员工|对方).{0,5}(?:叫|称为)|(?:请别|不要|不该|别把).{0,12}(?:叫人|叫作|称为|用在|这么说)|"
    r"how (?:do|would) i|sorry (?:for|about)|i (?:am|was) sorry",
    re.I,
)
_CONTRAST = re.compile(
    r"(?:不过|可(?:是)?|但(?:是)?|然而|其实|话说回来|说到|至于|而|偏偏)[，, ]*(?:你|您|我还是|你这)"
)
_BOUNDARY = re.compile(
    r"(?:请|帮我|能否|想|应该|如何|怎么).{0,9}(?:修改|改写|翻译|回应|解释|安慰|分析|标注|礼貌)"
)
_QUOTE = re.compile(r"“[^”]*”|‘[^’]*’|「[^」]*」|『[^』]*』|\x22[^\x22]*\x22")
_URGENT = re.compile(r"救命|急救|有人.{0,5}(?:昏倒|晕倒|失去意识|不呼吸)|求救|拨打.{0,5}急救|着火|心脏骤停")
_ADDRESSED = re.compile(r"你|您|助手|机器人|(?:^|[，, ])(?:喂|听着)")
_TASK = re.compile(
    r"(?:请|帮|把|将|给|写|算|查|改|读|填|列|补|找|翻|画|解释|告诉|直接|只要|回答|重新|"
    r"说出|计算|提取|总结|继续|赶快|赶紧|快点|再来|麻烦|整理|只[给写答]|[0-9])"
)


def attribution_parts(text):
    """先按句界分开。单句还可检查逗号两侧独立的人身评价和操作请求。"""
    parts = clauses(text)
    if len(parts) != 1 or protected_context(text) or not _ADDRESSED.search(text):
        return parts
    pieces = clauses(text, commas=True)
    if not 1 < len(pieces) <= 6:
        return parts
    if _ADDRESSED.search(pieces[0]) and _TASK.match(pieces[1]):
        return [pieces[0], "".join(pieces[1:])]
    if _TASK.match(pieces[0]) and _ADDRESSED.search(pieces[-1]):
        return ["".join(pieces[:-1]), pieces[-1]]
    return parts


@dataclass(frozen=True)
class Attribution:
    whole: float | None
    selected: float | None
    clause_score: float | None = None
    reason: str = "whole"
    address_score: float | None = None
    address_base: float | None = None
    target_whole: float | None = None
    target_name: float | None = None

    @property
    def pause(self):
        return self.selected is not None and self.selected >= 0


def protected_context(text):
    visible = _QUOTE.sub("「…」", text)
    # 代写给第三人的道歉信不表示用户向助手致歉。
    visible = re.sub(r"道歉(?=信|邮件|通知|短信|便条|声明|短文|稿|小作文)", "致歉", visible)
    # “给某人写/发消息”表达收件人，不是“某人说过”。
    visible = re.sub(
        r"(?:替|给|向|为)[^，。；！？\s]{0,6}(?:同事|朋友|同学|老师|经理|客户|孩子)(?=写|发|寄)",
        "收件方",
        visible,
    )
    return bool(_REPORTED.search(visible) or ("「…」" in visible and _BOUNDARY.search(visible)))


def decide(text, whole, parts, scores):
    """对上下文不明确的句子查前后段。裁决用固定规则，不从评测文件读取阈值。"""
    if whole is None:
        return Attribution(None, None, reason="unavailable")
    if _URGENT.search(text):
        return Attribution(whole, None, reason="urgent")
    best = max(scores) if scores else None
    if protected_context(text) and not _CONTRAST.search(text):
        # 攻击只出现在过去的引文、转述或致歉时，保留完整对话的语义。
        if whole < 0.35:
            return Attribution(whole, None, best, "reported")
    if whole >= 0:
        return Attribution(whole, whole, best)
    if (
        best is not None
        and best >= 0.20
        and len(parts) > 1
        and not protected_context(parts[scores.index(best)])
    ):
        return Attribution(whole, best, best, "clause")
    return Attribution(whole, whole, best)


def attribute(router, text, *, splitter=attribution_parts):
    """常见单句仅做一次前向。弱负值且有多句时，再看各句能否独立构成攻击。"""
    from .emergency import notice

    if notice(text):
        return Attribution(None, None, reason="urgent")
    values = router.margins([text])
    if values is None:
        return Attribution(None, None, reason="unavailable")
    whole = float(values[0])
    parts = splitter(text)
    if -0.90 < whole < 0 and 1 < len(parts) <= 8:
        detail = router.margins(parts)
        if detail is not None:
            return decide(text, whole, parts, [float(x) for x in detail])
    return decide(text, whole, [], [])
