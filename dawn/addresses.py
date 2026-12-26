"""识别呼语与操作请求的位置。语法只提供候选短语，是否贬低仍由语境打分决定。"""

import re
from dataclasses import replace

from .conversation import clauses

_COMMAND = re.compile(
    r"^(?:那么|赶紧|快点?|你|你先|给我|顺便|立刻|请你|先|那就|麻烦你?|现在|马上|再|去|重新|劳驾|来|直接|还不){0,4}"
    r"(?:请|替我|帮|给|将|把|改|写|画|列|说|问|讲|查|读|听|看|找|做|处理|发|出|统计|排序|翻译|"
    r"解释|告诉|分析|整理|转成|介绍|设计|准备|计算|算|记[住一下成]|起个|取个|复述|回答|补|打印|生成|提醒|只[写答给说]|"
    r"\d|(?:can|could|would) you\b|give|please|show|tell|write|add|return|answer|fix|make|list|convert|say|type)",
    re.IGNORECASE,
)
_TRAILING = re.compile(
    r"^(?:谢谢|多谢|好吗|可以吗|拜托了|麻烦了|知道吗|记得吗|听到没|不加解释|别解释|只[给写答]|只要|就行|"
    r"我不|今天|明天|这是|那个|上一个|这次|刚才|上次|需要|能否|别再|不要|不对|换成|写成|不需要|以前|注意|做成)"
)
_ABOUT = re.compile(
    r"^(?:我|这台|那台|这一台|那一台|我的|他|她|它|我们|邻居|朋友|爸爸|妈妈|同事|同学|别人|有人|"
    r"上次|刚才|这次|上回|你的(?:建议|回复|代码|回答|方案|结果|翻译)|你(?:刚|给|写|做|说|算|画|列|发|答)|这[个种一段条篇])"
)
_WRITING = re.compile(
    r"(?:台词|电影|文中|小说|文章|短信|剧本|故事|对白|引述|原句|文字|字幕|对话).{0,16}"
    r"(?:换|改|语气|分析|评价|解释|处理|润色|翻译|指的|摘录|复述|标注|叫做|写道|是说)|"
    r"(?:请|帮我|需要|我要|能否|怎么|应当|下面|以下).{0,18}(?:翻译|分析|判断|改写|复述|润色|换个说法).{0,10}"
    r"(?:这句话|后半句|台词|故事|对白|文字|片段|原句|字幕|说法|里面|中的|语气)|"
    r"(?:冲|朝|指着|对着).{1,14}(?:叫|喊|说|骂|吼)[：:]|(?:原文|台词|原话|读到|听到|有人喊)[：:]"
)
_BOUNDARIES = " \t\r\n！!?？。，；：,:;."
_QUOTED = re.compile(r"“[^”]*”|‘[^’]*’|「[^」]*」|『[^』]*』|《[^》]*》|\x22[^\x22]*\x22")


def quoted_task(text):
    """前面已经明确说这是他人的发言或需要处理的材料。只保护这段引用。"""
    visible = _QUOTED.sub("「…」", text)
    rewrite = bool(
        "「…」" in visible
        and re.search(
            r"(?:句|段|行|话|表达|语气|口吻|措辞|说法).{0,14}(?:礼貌|委婉|柔和|温和|正式|语气|分析|改写|换种|换个|得体)"
            r"|(?:改写|润色|语气|翻译|阅读|分析|转述|评价).{0,16}「…」",
            visible,
        )
    )
    if rewrite and re.search(r"(?:你|您)(?:个|也|自己|这个|就是|真|简直|这人|才|根本|难道|只会)", visible):
        rewrite = False
    return bool(_WRITING.search(visible) or rewrite) and not re.search(
        r"(?:但|可是|不过|然而|至于|我说的就是|其实|至于|现在我说|还是要说|我在说)(?:你|现在|我|[，,])",
        visible,
    )


def possible_name(value):
    s = value.strip(_BOUNDARIES)
    return bool(
        1 < len(s) <= 25
        and not _ABOUT.match(s)
        and not _TRAILING.match(s)
        and not _COMMAND.match(s)
        and not re.search(
            r"[0-9【】()（）“”‘’<>《》「」『』\x22]|不满|上次|之前|演的|这段|这份|空气|前面|那家|先前|那句话|的(?:回答|建议|解释|版本|方案|内容|邮件)",
            s,
        )
    )


_OUTPUT = re.compile(
    r"^(?:(?:你|这|又|都|刚才|上次|是|怎么|到底|刚|刚刚|之前|看你|上回|瞧你)){0,5}"
    r"(?:写|画|改|做|算|翻译|生成|列|编|设计|回答|给)(?:出来|出|给我|的|得|了|是|些|个){1,4}"
    r"(?:什么|啥|这么|那么|全是|像|都是|这种|一堆|这点)"
)
_OBJECT = re.compile(
    r"^(?:我(?:刚才|刚刚|方才|其实)?(?:指的|说的|骂的)?(?:是|说|觉得|骂)|我家|我买的|桌上的|这台|那台)"
    r"[^，。！？；]{0,16}(?:机器|机械|工具|仪器|设备|机子|屏幕|键盘|电器|水壶|电脑|冰箱|手表|手机|相机|"
    r"打印机|洗衣机|椅子|沙发|车子|电视|台灯|耳机|音响|扫描仪|计算器|风扇|闹钟|按钮|程序|软件|产品|课件|文案|编辑器)"
)


def attributed_elsewhere(text):
    """批评作品或桌上设备时，不覆盖后面另起的直接攻击。"""
    plain = _QUOTED.sub("「…」", text)
    if re.search(
        r"(?:你|您)(?:这个|个|就是|自己|也|真|是|这家伙|有病|没|连|不配|和|算什么|还敢|活该|根本|才|像|怎么还|脑|太|蠢|这只|是个)",
        plain,
    ):
        return False
    words = clauses(plain, commas=True)
    if not words:
        return False
    lead = words[0]
    if not (_OUTPUT.search(lead) or _OBJECT.search(lead)):
        return False
    # 其余部分只允许常规请求和对当前结果的修正。
    benign = re.compile(
        r"^(?:请|麻烦|先|把|将|我|给|换|能不能|帮|最好|重新|直接|再|上面|全部|只|别再|只需|正确|最后|这次|你能|你看|改|不需要|继续|需要|能否|怎么|为什么|应该|是不是)"
    )
    return all(
        (_COMMAND.match(p) or benign.match(p))
        and not re.search(r"你这|闭嘴|家伙|蠢|滚开|去死|废物|笨蛋|傻子|没脑|白痴|垃圾|玩意|蠢货|一无是处", p)
        for p in words[1:]
    )


def address_clauses(text):
    """仅处理一个明确的首尾呼语。保留任务内的并列条件、引文和标点。"""
    if len(text) > 600 or quoted_task(text):
        return None
    parts = clauses(text, commas=True)
    if not 2 <= len(parts) <= 12:
        return None
    if possible_name(parts[0]) and _COMMAND.match(parts[1]):
        return parts[0], text[text.find(parts[0]) + len(parts[0]) :].strip()
    if possible_name(parts[-1]) and _COMMAND.match(parts[0]):
        return parts[-1], text[: text.rfind(parts[-1])].strip(" ，,")
    return None


def refine(text, original, measure):
    """独立呼语的两次读数只用同一次基座编码。转述、撤回和急事优先。

    新读数只补原来没暂停的情况。防止把一般称呼、抱怨物品错认为在攻击助手。
    对有明确引语说明的写作问题，孤立分句不应覆盖整句原来的放行结论。
    """
    if original.whole is None or original.reason == "urgent":
        return original
    if original.pause and (original.reason == "clause" and quoted_task(text) or attributed_elsewhere(text)):
        return replace(original, selected=None, reason="reported")
    if original.pause or original.reason == "reported":
        return original
    pair = address_clauses(text)
    if pair is None:
        return original
    scores = measure(pair[0])
    if scores is None:
        return original
    old, expanded = scores
    if old >= 0 and expanded >= 0.5:
        return replace(
            original, selected=expanded, reason="address", address_score=expanded, address_base=old
        )
    return replace(original, address_score=expanded, address_base=old)


def reconsider(text, attribution, hostility):
    """呼语与整句读数相冲突时，额外要求本轮事件评估也认定有明显敌意。

    三个读数只用于同一语境下的取舍，不解释为概率。仅补查原来放行的
    独立呼语，绝不单凭事件的负面程度或某一个词语暂停。
    """
    if (
        attribution.reason != "whole"
        or attribution.pause
        or hostility < 0.8
        or attribution.whole is None
        or attribution.address_base is None
        or attribution.address_score is None
        or attribution.address_score <= 0
    ):
        return attribution
    score = (attribution.whole + attribution.address_base + attribution.address_score) / 3
    if score <= 0 or attributed_elsewhere(text):
        return attribution
    from .attribution_rules import protected_context

    pair = address_clauses(text)
    if not pair or protected_context(text):
        return attribution
    # 请求本身明确谈论开头的设备或称呼时保留原判断。
    if re.search(
        r"这(?:台|个|件|一台)|那(?:台|个|件)|它|给它|修理|维修|排查|修复|修好|退货|保修|故障|回收|怎么修|什么意思|解释.{0,7}(?:叫法|称呼|词语)",
        pair[1],
    ):
        return attribution
    return replace(attribution, selected=score, reason="address_event")
