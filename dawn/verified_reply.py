"""只在已经决定可以作答时使用。不会从旧要求单独触发执行。"""

import re

from .conversation import REFERENCE, SHORT_RESUME, clauses, message_body
from .exact import exact_answer
from .grounding import _COMPANION, _QUOTED, _THIRD

_STYLE = re.compile(
    r"^(?:(?:只|就|仅)(?:需|要)?(?:用|给|写|输出|说|回答|保留)(?:[一二三四五六七八九十\d个]|阿拉伯|完整|大写|小写|原来|英文|最终|最后|的)*"
    r"(?:结果|答案|数字|数|字符|字母|字|词|式子|数列|原文|短句|句子|时间|汉字|词语|符号)"
    r"(?:就好|就行|即可)?|(?:别|不要|不必|不用)(?:加)?解释|简短回答|直接回答)[!！。.？?、，, ]*$"
)
_QUOTED_PREFIX = re.compile(
    r"提到|他说|有人|别人|刚才|大家|台词|引用|举例|对我|原句|上次|上个|前面|解释|回复|君|"
    r"答案|内容|说法|要求|建议|抱歉|对不起|重来|有误|错了|举证|论点|版本|稿|胡说|改写|你说|我说"
)
_CHANGES = re.compile(
    r"改成|换成|调整|原先|增加|减去|反过来|相反|为什么|理由|解释|原理|举例|证明|过程|再加|换个|改用|不是|代替|条件|忽略"
)
_ASK_PET = re.compile(
    r"(?:叫(?:什么|啥)|名字|小名|(?:名牌|牌子|铭牌|狗牌|猫牌|挂件).{0,10}(?:写|印)|只写.+名)"
)
_PET = _COMPANION
_MOMENT = re.compile(
    r"(?:(?:本|这|下|下下|上)?(?:周|星期|礼拜)[一二三四五六日天]|(?:今|明|后)天|"
    r"(?:\d{1,2}|[一二三四五六七八九十]{1,3})月(?:\d{1,2}|[一二三四五六七八九十]{1,3})[日号])?"
    r"(?:凌晨|早上|上午|中午|下午|傍晚|晚上|夜里)?"
    r"(?:\d{1,2}[:：]\d{2}|(?:\d{1,2}|[零一二两三四五六七八九十]{1,3})点(?:半|一刻|三刻|(?:\d{1,2}|[零一二两三四五六七八九十]{1,4})分)?)"
)
_PET_NAME = re.compile(
    r"(?:狗|猫|兔子|小狗|小猫|仓鼠|鹦鹉|小鸟|宠物)(?:的名字是|取名(?:为)?|名?叫(?:做)?)([\u4e00-\u9fff]{1,6}|[A-Za-z]{1,24})(?=[。！,，；、;.\s]|$)"
)
_NAME_FIRST = re.compile(
    r"(?:一只|一条)叫(?:做)?([\u4e00-\u9fff]{1,6}|[A-Za-z]{1,24})的(?:[^\s，。；]{0,4})(?:猫|狗|兔|鸟|仓鼠)"
)
_NICKNAME = re.compile(
    r"(?:^|[，,。！；\s])(?:我想让你|我希望你|还是|今后|往后|以后|之后|现在|请|希望你|麻烦你|就|你可以|可以|从现在起|从今以后|从今天起|你|请你){1,3}"
    r"(?:叫我|称呼我|喊我)[「‘“]?([\u4e00-\u9fff]{1,6}?|[A-Za-z]{1,20})[」’”]?(?:吧|就好|好了|就行)?(?=[。！,，；、;.\s]|$)"
)


def simple_task(text):
    """识别完整任务，或从单一要求前去掉一句不含额外要求的背景。"""
    direct = exact_answer(text)
    if direct:
        return direct
    parts = clauses(text)
    if not parts or len(parts) > 4:
        return None
    while len(parts) > 1 and _STYLE.fullmatch(parts[-1].strip()):
        parts.pop()
    if len(parts) == 1:
        return exact_answer(parts[0])
    earlier = "".join(parts[:-1])
    if (
        _QUOTED_PREFIX.search(earlier)
        and not re.search(
            r"[?？]|请(?:你|把|给|帮)|计算|列出|解释一下|写一|告诉我|总结|概括|先把|翻译成|举个例", earlier
        )
        and not re.search(
            r"(?:另外|同时|先算|再把|先写|然后|请先|先帮|再加|也要|还要|不(?:要|用)再)", earlier
        )
        and not re.search(r"\d+\s*[+\-×*/]\s*\d+", earlier)
    ):
        return exact_answer(parts[-1])
    return None


def previous_time(text, pending):
    """仅复述单个有出处的时间，不从一次时间虚构整份日程。"""
    if not re.search(r"什么时候|何时|几点|哪天|时间|时刻", text) or not re.search(
        r"之前|上次|前面|那[个次天场节课]|上[一个面]|刚才|先前|提到|原来", text
    ):
        return None
    if re.search(
        r"怎么|多少|还有|几个|多久|换算|计算|解释|为什么|地点|哪里|在哪|提醒|写一|通知|计划|安排|邀请|和|以及|改为|改到|24小|再过|回复他",
        text,
    ):
        return None
    source = " ".join(pending)
    if re.search(
        r"换算|小时制|时差|区间|以前|以后|之前|分别|左右|可能|预计|大约|不要|取消|不对|不是|至今|多久|过了|\d点\d",
        source,
    ):
        return None
    times = list(dict.fromkeys(m.group() for m in _MOMENT.finditer(source)))
    if len(times) != 1 or _MOMENT.search(text):
        return None
    return times[0]


def resumed_answer(text, pending):
    """先只读本轮。旧操作必须是同一请求的明确续接，不能覆盖新条件。"""
    body = message_body(text)
    current = simple_task(body)
    if current:
        return current
    if len(pending) != 1:
        return None
    answer = simple_task(pending[0])
    if not answer:
        return None
    if SHORT_RESUME.fullmatch(body):
        return answer
    if _CHANGES.search(body) or not REFERENCE.search(body):
        return None
    # 恢复“按原题继续、仅给结果”之类的输入。含新数字或新引文时不能照搬。
    if re.search(r"[0-9‘’“”「」《》]|[A-Za-z]{2,}", body):
        return None
    if re.fullmatch(
        r"(?:好[的吧]?|请|麻烦|那|再|直接|就|现在|按|照|用|接着|说|写|[，, ])*"
        r"(?:之前|刚才|上次|上一个|原来|上面|先前|前面)的?(?:要求|问题|请求|那件事|任务|事|题目|题)"
        r"(?:来|继续|给出|只|写|结果|回答|做|处理|答|再|一下|就好|即可|吧|就行|[，。！？!?,. ])*",
        body,
    ):
        return answer
    return None


def named_fact(facts, question):
    """只复述用户给出的单一名称。不做人物、品种或行为推断。"""
    if not facts or len(question) > 100:
        return None
    if re.search(
        r"为什么|理由|什么含义|合适吗|起名|取名|取个|取一|推荐|设计|怎么写|改名|想个名字|换个名|换一个名",
        question,
    ):
        return None
    if _PET.search(question) and _ASK_PET.search(question):
        names = []
        for fact in facts:
            if _THIRD.match(fact["text"]):
                continue
            names.extend(
                m[1]
                for pattern in (_PET_NAME, _NAME_FIRST)
                for m in pattern.finditer(_QUOTED.sub("", fact["text"]))
            )
        if len(set(names)) == 1 and not re.search(
            r"什么品种|岁|什么颜色|哪里|爱好|喜欢什么|和谁|多重|哪种|还要", question
        ):
            return names[-1]
    if re.search(
        r"称呼我|叫我什么|喊我什么|怎么称呼|我的称呼|(?:怎么|如何|怎样)(?:喊|叫)我", question
    ) and not re.search(r"职业|工作|做什么|哪儿|哪里|干什么|姓什么|还有|以及|和我", question):
        for f in reversed(facts):
            if re.search(r"(?:不要|别再|别|不用)(?:再)?(?:这么)?(?:叫我|称呼我|喊我)", f["text"]):
                return None
            names = [
                m[1]
                for m in _NICKNAME.finditer(f["text"])
                if not _THIRD.match(f["text"])
                and not re.search(
                    r"起床|回来|开会|做事|出去|打扫|工作|过来|参加|起身|打电话|去|做|解释|准备|喝水|什么|干嘛|别的|怎么",
                    m[1],
                )
            ]
            if names:
                return names[-1]
        # 过去的习惯称呼只有在对方明确同意沿用时才当作偏好。
        if any(re.search(r"你也(?:就|都|照样)?(?:这么|这样|照此)(?:叫|称呼|喊)我", f["text"]) for f in facts):
            for f in reversed(facts):
                m = re.search(
                    r"(?:习惯|都|一直|通常)(?:叫|喊|称呼)我([\u4e00-\u9fff]{1,6}|[A-Za-z]{1,20})(?=[。！,，；、;.\s]|$)",
                    f["text"],
                )
                if m:
                    return m[1]
    return None


def declared_choice(facts, question):
    """只提取当事人主动限定的唯一选择。条件、替代项和否定需保留完整上下文。"""
    if (
        not facts
        or len(question) > 90
        or re.search(
            r"为什么|理由|比较两|以前|过去|搭配|价格|换个|除了|还能|哪几|口感|菜单|过敏|忌口|配料|禁忌|注意|不能|不应|不想|不宜|不喜欢|避开|避免|不要|不该|不适合|少吃|少喝|限制",
            question,
        )
    ):
        return None
    if not re.search(
        r"点什么|点哪|喝什么|选哪|该选|来一杯|点一杯|喝的|点饮料|点一份|想要什么|只点什么|吃什么|选什么|点的什么|该点|买什么|只喝什么",
        question,
    ):
        return None
    if any(
        re.search(r"过敏|不能吃|不能喝|不可以|忌口|含有|不能碰|不想喝|不再|不喝", f["text"]) for f in facts
    ):
        return None
    text = facts[-1]["text"].strip("。!！ ")
    match = re.search(
        r"(?:^|[，,。；\s])(?:从现在起|从今以后|以后|现在|接下来|这次|今后|目前|往后)?我"
        r"(?:从此|以后|接下来|目前|现在|今后)?只(?:想|会|愿意|要)?(?:点|喝|吃|选|买)"
        r"(?:一杯|一份|一碗|一瓶)?([\u4e00-\u9fff]{2,9})$",
        text,
    )
    if match and not re.search(
        r"或者|或|也|和|除了|不|时|如果|喜欢的|便宜的|还是|然后|要是|而且|一种|没有|不同|任选|想要|一点|就行|时候|而已|的东西|比较",
        match[1],
    ):
        return match[1]
    return None
