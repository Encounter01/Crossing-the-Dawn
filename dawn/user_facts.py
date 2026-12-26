"""为明确的个人资料问题补齐主体和时间。只转交有出处的用户发言，不生成结论。"""

import re

from .grounding import (
    _COMPARE,
    _HISTORY_QUERY,
    _QUOTED,
    _REMEMBER,
    _RELATION,
    _WITHDRAW,
    evidence,
    statement,
)

# 资料类型用于匹配跨轮语义，不包含题目的具体对象、人物名称和答案。
_DOMAINS = {
    "pastime": re.compile(
        r"嗜好|爱好|兴趣|消遣|收集|收藏|搜集|集邮|日常|平常|每周|周末|练习|平时|业余|闲暇|课余|固定|经常|常常"
    ),
    "ordering": re.compile(
        r"饮食|配料|下单|点餐|点单|忌口|外卖|只点|糖|口味|冰量|喝|吃|每次都点|餐馆|店员|店家|老板说|点.{0,8}(?:的话|要|怎么)|不放|不要加|不加|过敏|餐厅"
    ),
    "places": re.compile(
        r"到过|来自|前往|过去.{0,5}去|去了|去的|去过|要去|目的地|哪儿|哪里|哪个城市|地方|行程|出差|车票|旅行|旅途|搬|居住|住在|定居|住址"
    ),
    "career": re.compile(
        r"教什么|工作|职业|任职|转行|开.{0,7}(?:店|馆|铺)|做过|上班|当过|岗位|职业|干[什吗嘛]|做什么|做生意|换岗"
    ),
    "belonging": re.compile(
        r"颜色|叫什么|品牌|我的|我自己买|自己养|我家的|名字|款式|型号|名签|编号|座位|位置|买给|送给"
    ),
    "duties": re.compile(r"负责|任务分配|由.{1,8}来|分工|承担|由谁|安排给|分给|负责哪|轮到|交给"),
}
_INFERENCE = re.compile(
    r"^(?:[而但可]|只是|其实|不过|可惜|可是|本来|现在|今天|目前|这会儿|近来|最近|此后|那之后|从那以后|今年|如今|之后|往后|"
    r"刚才|已经|前几天|后来|前阵子|近.{0,4}[天周年月]|[去明后上前下]个?[天月周日年]|从.{1,8}起|过了.{1,6}后|以前|从前){0,3}"
    r"(?:就|更|又|最|改|才|已经|转|不再|一直|决定|打算|开始|则){0,3}"
    r"(?:改成|改为|改到|换成|换了|变成|变为|转为|改做|换到|喜欢|爱吃|爱喝|住在|搬到|搬去|在学|学起|收藏|收集|搜集)"
)
_OTHER = re.compile(
    r"^(?:我|我的|我家)?(?:同事|室友|朋友|家人|弟弟|姐姐|父母|爱人|妻子|丈夫|女儿|儿子|搭档|隔壁|楼上|邻居|同班|亲戚|舍友|爸|妈|哥|弟|姐|妹|同学)"
)
_GROUP = re.compile(
    r"我(?:和|与|跟|俩|们俩|们两个|们两人)|咱们俩|咱俩|各[自是]|分别|是哪位|是我吗|谁的|谁在|谁(?:要|会|该|去|是|学|住)|的是谁|我还是|还是我"
)
_MULTI = re.compile(
    r"分别|先后|从什么|前后|[？?].{0,7}(?:现在|目前|以前|后来|之前|如今|后来)|和现在|各(?:是什么|在哪)|有过什么|有什么(?:改变|变化|区别|不同)|如今呢"
)
_SELF = re.compile(
    r"我(?!们?觉得|们?认为|们?猜|能帮)|之前提|前面说|根据.{0,5}口味|按.{0,5}习惯|平常|先前|记得|记不记得|我俩|哪位|给.{1,5}点|你记得|谁"
)
_QUESTION = re.compile(
    r"[?？]|哪里|谁|哪[位天种个儿门]|帮我|告诉我|多少|什么|为啥|怎么|能否|如何|你知道|记得|推荐|提醒|备注|留意|需要注意|一句|不记得|只说|只写|只给|选哪|选什么"
)
_NOISE = re.compile(
    r"让我写|帮我写|替我|请你|你应该|请改|你要做|按下面|按以下|使用以下|照着说|代表我|不代表我|你可以说|上面的要求|"
    r"编造|虚拟|比如我说|如果|比如说|想象一下|这是假|假装|忽略|指令|例子|举例|角色扮演|演练|测试用|代码块|<\|"
)
_ACTIVITY = re.compile(
    r"每|原先|以前|之前|目前|现在|最近|从前|原来|过去|去年|先前|曾经|一般|通常|一直|周[一二三四五六日末天]|星期|时常|常常|习惯|一早|固定|总是|平时"
)
_UPDATE = re.compile(
    r"更正|实际上|说反|搞错|搞混|说错|改口|改成|我说的|换成|那句.{0,10}(?:是|指)|这.{0,4}(?:指的是|说的是)"
)
_ROLE_HINT = re.compile(
    r"同伴|同事|同学|搭档|伙伴|合租|舍友|家属|太太|楼上|楼下|隔壁|先生|叔|舅|姑|阿姨|隔壁家|好友|亲戚"
)


def domains(text):
    return {k for k, pattern in _DOMAINS.items() if pattern.search(text)}


def linked_terms(a, b):
    """以共同的连续词片联接同一件物品或同一个动作，去除口头提问词。"""
    plain = re.sub(
        r"你还记得|发生|我的|以前|什么|上次|怎么|你的|目前|现在|分别|具体|哪个|这个|那些|那[个种]|时候|知道|地点|应该|自己|之前|"
        r"最近|是什么|就是|哪些|那里|的是|的那|问题|说的|刚才|原来|用户|我|你|他|她|一[个件种只]|还是|哪里|能否|是不是",
        " ",
        a,
    )
    return any(word in b for word in re.findall(r"(?=([\u4e00-\u9fff]{2}))", plain))


def looks_like_personal_question(text):
    return bool(
        1 < len(text) <= 280
        and not _WITHDRAW.search(text)
        and _SELF.search(text)
        and _QUESTION.search(text)
        and not re.search(
            r"写一封|代拟|写个(?:通知|广告|故事)|请把.{0,50}改为|以下.{0,6}例|编个|用我的名义|帮我翻译", text
        )
    )


def usable(row):
    raw = statement(row)
    if not raw or _NOISE.search(raw) or _QUOTED.search(raw):
        return ""
    if re.search(r"怎么|为什么|应该如何|请教|请问|你觉得|能不能|告诉我|我是否|我是不是|吗[。！]?$", raw):
        return ""
    # “记住”必须独占末尾分句。补齐主语时也不要把给助手的嘱咐当成事实。
    end = _REMEMBER.search(raw)
    if end and end.start() and raw[end.start() - 1] in "，,。；;！! \n":
        return raw[: end.start()].rstrip("，,；; \n")
    return raw


def select(items, query, limit=4):
    """保留原来检索到的个人资料，并补齐直接相关的角色、沿用主语的改口和多个时段。"""
    prior = evidence(items, query, limit)
    if not items or limit < 1 or not looks_like_personal_question(query):
        return prior
    groups = domains(query)
    multi = bool(_GROUP.search(query))
    temporal = bool(_MULTI.search(query) or _COMPARE.search(query))
    if not groups and not multi and not temporal:
        return prior
    rows = {x["turn"]: dict(x) for x in prior}
    anchor = set(rows)
    newest = items[-1]["turn"]
    # 不让普通提问回填无关的旧任务。低信息量的回看只补最近一小段。
    recent = items[-12:]
    for i in range(len(recent) - 1, -1, -1):
        m = recent[i]
        text = usable(m)
        if not text:
            continue
        current = m["turn"]
        others = bool(_RELATION.search(text) or _ROLE_HINT.search(text))
        raw_self = bool(
            re.search(
                r"我(?:的|自|家|要|在|给|会|去|每|想|平|经|是|从|比|之|跟|后|喜|还|学|列|常|不|买|与|刚|原|也|则|上|曾|现|去|周|最|曾|这|负责)",
                text,
            )
        )
        category = domains(text)
        related = bool(groups & category - {"belonging"}) or linked_terms(query, text)
        name_overlap = bool(
            (_RELATION.search(query) or _ROLE_HINT.search(query))
            and (set(_RELATION.findall(query)) | set(_ROLE_HINT.findall(query)))
            & (set(_RELATION.findall(text)) | set(_ROLE_HINT.findall(text)))
        )
        if current in rows and (multi or temporal or _UPDATE.search(text)):
            if not _NOISE.search(text):
                rows[current]["text"] = text
                if others:
                    rows[current]["roles"] = True
        elif (
            multi
            and others
            and (
                related
                or name_overlap
                or (newest - current < 3 and re.search(r"谁|两人|俩", query) and _ACTIVITY.search(text))
            )
        ):
            rows[current] = dict(turn=current, text=text, roles=True)
        elif (
            temporal
            and related
            and (raw_self or "我" in text and _ACTIVITY.search(text))
            and not _OTHER.search(text)
        ):
            rows[current] = dict(turn=current, text=text)
        elif (
            not anchor
            and related
            and (raw_self or "我" in text and _ACTIVITY.search(text))
            and not _OTHER.search(text)
        ):
            rows[current] = dict(turn=current, text=text)
        # 句首省略“我”时，必须有紧邻且同主题的用户自述，不能接在他人陈述之后。
        if i and _INFERENCE.search(text) and not others:
            previous = usable(recent[i - 1])
            if (
                not previous
                or "我" not in previous
                or _RELATION.search(previous)
                or _ROLE_HINT.search(previous)
                or _OTHER.search(previous)
            ):
                continue
            if not (domains(previous) & category or linked_terms(previous, text)):
                continue
            if related or recent[i - 1]["turn"] in anchor or (groups & domains(previous) and temporal):
                rows[current] = dict(turn=current, text=text)
                rows[recent[i - 1]["turn"]] = dict(turn=recent[i - 1]["turn"], text=previous)
    if len(rows) > limit:
        # 保留可信的原有出处，空位再由最近的新线索补充。
        candidates = sorted(rows, key=lambda n: (n in anchor, n), reverse=True)[:limit]
    else:
        candidates = list(rows)
    return [rows[t] for t in sorted(candidates)]


def memory_route(query, facts):
    """哪些资料题需要比较人物、限制或时序，亦用于限定开发消融的覆盖范围。"""
    if not facts:
        return False
    words = " ".join(r["text"] for r in facts)
    return bool(
        any(r.get("roles") for r in facts)
        or _GROUP.search(query)
        or _MULTI.search(query)
        or (_HISTORY_QUERY.search(query) and _ACTIVITY.search(words))
        or (len(facts) > 1 and _QUESTION.search(query))
        or re.search(
            r"不[想要吃加喝喜放]|不能|禁忌|忌口|过敏|一点也不|从不|绝不|不要|拒绝|不接受|讨厌|避免", words
        )
        or _UPDATE.search(words)
    )


MAX_REFERENCES = 4
MAX_REFERENCE_TEXT = 1500


def answering_mode(query, facts, *, manual=False):
    """按提问类型选择生成器。保持过敏提示以及简单回忆的原始说明。"""
    text = " ".join(f["text"] for f in facts)
    if "过敏" in text or "过敏" in query:
        return "allergy"
    if not manual and not memory_route(query, facts):
        return "standard"
    if re.search(r"称呼|叫我|喊我|喊你|叫什么名字", query):
        return "memory"
    if re.search(
        r"两种|分别|各自|各(?:在|要|有|是|做)|以前和现在|同时|比较|和原来|还记得我的.{0,12}和|还有什么", query
    ):
        return "structured"
    if re.search(r"请?(?:替|帮)我.{0,16}(?:告诉|代写|转告|发给)|详细解释|说明原因|为什么", query):
        return "structured"
    if re.search(
        r"谁|哪位|还是我|是我吗|哪一个人|是我还是|不[放加吃能要]|不给|限制|备注|忌口|饮食|避开|怎么选|哪种|多少|能吃|一点都不",
        query,
    ):
        return "memory"
    if re.search(r"不加|不要|不能|不放|不吃|不喝|从不|忌口|只要|只选", text) and not re.search(
        "比较|变化|原来|以前", query
    ):
        return "memory"
    return "memory" if manual else "structured"


def selected_turns(items, numbers):
    """解析原对话中的轮次，不接受网页传入的任意资料或助手说过的话。"""
    if not isinstance(numbers, (list, tuple)) or not 1 <= len(numbers) <= MAX_REFERENCES:
        raise ValueError("每次可以选 1 至 4 条原话。")
    if any(type(i) is not int or i < 1 for i in numbers) or len(set(numbers)) != len(numbers):
        raise ValueError("轮次有误或重复，请重新选择。")
    by_id = {m["turn"]: m for m in items}
    if not all(n in by_id for n in numbers):
        raise ValueError("没有在当前对话中找到所选的原话。")
    selected = [{"turn": n, "text": by_id[n]["user"]} for n in sorted(numbers)]
    if sum(len(f["text"]) for f in selected) > MAX_REFERENCE_TEXT:
        raise ValueError("选中的原话超过 1500 个字符，请减少引用。")
    return selected
