"""在选择到的依据旁寻找另一个主体或时段。保留整句，不替生成器填写人名或答案。"""

import re

from .grounding import _JOB, _RELATION, _WITHDRAW, _QUOTED, _REATTRIBUTE, topic
from .user_facts import domains, linked_terms, select, usable

_COMPARE = re.compile(
    r"各自|各是|我(?:们|和|跟|与|俩)|谁|分别|还是我|的是我|哪(?:一)?位|和现在|先后|以前.*现在|变化|不同|改变"
)
_RECALL = re.compile(
    r"我|本人|自己的|之前|刚才|那位|上次|前面|说过|听我说|记得|你知道|要去|得去|谁|我们|哪一位|哪位|各自"
)
_QUESTION = re.compile(r"什么|哪|怎样|如何|怎么|谁|确认|记得|多少|告诉我|说说|说一下|叫|复述|[？?]")
_ROLE = re.compile(
    r"伙伴|搭档|亲友|舍友|随行|师傅|大伯|楼上|隔壁|同伴|表叔|表嫂|表弟|表姐|舅妈|婶婶|同事|好友|亲戚|邻居"
)
_ACTOR = re.compile(
    r"^(?:此后|原来|过去|目前|之前|现在|以前|最早|这次|本来|最近|后来|那时|上次|以前我)?"
    r"(?:我(?!们)|自己|本人|同事|同学|搭档|亲友|兄弟|亲戚|家人|对方|朋友|室友|同行|邻居|俩人|[他她它](?:们|家)?|[阿老小][\u4e00-\u9fa5])"
)
_REVISED = re.compile(
    r"^(?:我|这段时间|从那以后|从此|后来|近来|现在|目前|而|最近|到|已经|过去|那时|以前|原来|如今|今年|"
    r"(?:近|这|过去|上)?[去前今下明本两几0-9一二三四五六七八九十]{1,4}个?[周月年天日]){0,4}"
    r"(?:开始|就|已经|慢慢|终于|都|又|才|最近|逐渐|全|一直){0,3}"
    r"(?:改[为成做用到]|变成|换[为成了到]|调到|转[为去行向成]|变为|更喜欢|决定|最后|搬[往到]|现在|定在|最终)"
)
_NEGATIVE = re.compile(
    r"不要|不许|不想|不接受|只[吃选喝要]|一点也不|避免|不能|不准|别放|不加|不吃|不喝|不放|忌口|过敏"
)
_REQUEST = re.compile(
    r"麻烦|请(?:你|问|帮|按照|把|给|先|写|改)|帮忙|替我|复述|翻译|改写|解释一下|你先|能否|如何|能不能|给我写"
)
_TIME = re.compile(
    r"当时|当前|此刻|如今|现在|过去|原来|从前|原先|后来|最终|最后|上次|这次|去年|改[为成]|以前|之后|之前|最近|哪天|几点"
)
_GENERIC = re.compile(
    r"这件事|这个|那个人|哪一个|还是|那个|过去|之前|现在|我的|本人|自己|哪次|到底|会不会|目前|原来|什么|你说|平常|上面|前面|应该|觉得|哪里|的事|一下|时候|之前|接下来|怎样|是谁|记得|最近|哪种|叫做|安排|告诉|相关|我们|你们|上个|这个问题|同样|这次|别的|同事|朋友|明白|那些|想知道|我和|我的|怎么|可以|还要|喜欢|我想|有什么|干什么|事情|的是|没有|能够|各自|有关|一下|能不能|说说|到底|如何|变化"
)


def substantive_overlap(question, text):
    # 排除问句本身和泛指词，保留两个字以上的具体物件、行为或人名。
    q = _GENERIC.sub(" ", question)
    return linked_terms(q, text)


def needs_binding(query, facts):
    """只在存在多方归属或跨时段对照时调用成对学习的记忆问答。"""
    if not facts or re.search(
        "成语|翻译|标题|写一封|有什么建议|能推荐|帮我写|原理|过程|比较一下优缺点", query
    ):
        return False
    if re.search(
        r"有谁|是谁|哪个人|谁[做得在要来会叫爱写准备的学负责有去了]|我吗|我还是|还是我|哪一位", query
    ):
        return True
    if any(m.get("roles") for m in facts) and _COMPARE.search(query):
        return True
    return bool(
        re.search(r"我(?:养|买|哥|姐|给|替)|谁|自己[拿坐养买]|那个牌|我的.{0,10}(?:号码|编号|位置)", query)
        and any(holder(m["text"]) or re.search(r"送给|给.{1,8}准备|票|坐在|有只", m["text"]) for m in facts)
    )


_DIET_LIMIT = re.compile(r"忌口|不(?:能|可以|可|会)?[吃喝]|(?:不(?:要|能|可)?|别)[加放]|不含|不能有")
_SEASONING = re.compile(r"多加|多放|少加|少放|另外[放加]|要[加放]|加[点些]|放[点些]")


def restriction_mode(facts, mode):
    """多项忌口保留逐项回答，改口或配料加减同时出现时单独处理。"""
    if mode == "allergy" or not any(_DIET_LIMIT.search(x["text"]) for x in facts):
        return None
    if mode == "structured":
        # 同一句并列两个人的同类限制，交给成对问答。限制强度不同则分项核对。
        if len(facts) == 1 and (facts[0].get("roles") or holder(facts[0]["text"])):
            limits = _DIET_LIMIT.findall(facts[0]["text"])
            if len(limits) == 2 and limits[0] == limits[1]:
                return None
        return "structured"
    if mode == "memory" and any(
        (
            _REATTRIBUTE.search(x["text"])
            and holder(x["text"])
            and not re.search(
                r"(?:^|[，,；;。])我(?:本人|自己|个人)?(?:也|则|平时)?(?:不(?:能)?[吃喝]|忌的是|忌口是)",
                x["text"],
            )
        )
        or (_SEASONING.search(x["text"]) and _DIET_LIMIT.search(x["text"]))
        for x in facts
    ):
        return "restriction"
    return None


def holder(text):
    return bool(_RELATION.search(text) or _ROLE.search(text))


def personal_question(q):
    return bool(
        len(q) <= 280
        and _RECALL.search(q)
        and _QUESTION.search(q)
        and not (_WITHDRAW.search(q) or _QUOTED.search(q))
        and not re.search(
            "你是谁|你叫|你自己|你平时|讲一个|写一封|写个通知|下一句|解释一下|做法是什么|怎么算|算一下|怎么计算",
            q,
        )
    )


_ASK_ROLE = re.compile(
    r"^(?:我(?:的)?)?("
    + _RELATION.pattern
    + "|"
    + _ROLE.pattern
    + r")(?=的|本人|自己|家|喜欢|爱|不|准备|对|在|平常|是|会|有|要|想|平时|什么|哪|这|以前|现在|最)"
)


def ask_about_another(items, q, limit):
    """明确在问另一个人时，不用用户本人的单独资料猜测答案。"""
    s = re.sub(r"^(?:你还记得|你知道|还记得|请问|帮我查一下|帮我回忆一下|上次提到的|那位|那个|关于)", "", q)
    if not (_QUESTION.search(s) and len(s) <= 160 and not _QUOTED.search(q)):
        return None
    if re.match(r"^[他她](?:本人|自己|的|家|喜欢|爱|不|准备|对|在|平常|是|会|有)", s):
        return []
    role = _ASK_ROLE.match(s)
    if not role or _COMPARE.search(q) or "我" in s[role.end() :]:
        return None
    label = role[1]
    found = []
    for r in reversed(items):
        text = usable(r)
        if not text or label not in text or _REQUEST.search(text):
            continue
        if ("过敏" in text and "过敏" not in q and not domains(q) & {"ordering"}) or (
            "过敏" in q and "过敏" not in text
        ):
            continue
        if (
            substantive_overlap(s[role.end() :], text)
            or domains(s) & (domains(text) - {"belonging"})
            or (topic(text) & (topic(q) - {"identity", "possession", "preference"}))
            or (re.search(r"喜欢|爱好|喜好", q) and re.search("喜欢|爱好|兴趣|最爱|经常", text))
        ):
            found.append(dict(turn=r["turn"], text=text, roles=True))
            if len(found) == limit:
                break
    return list(reversed(found))


_MEASURE = re.compile(
    r"(?:[0-9]{1,8}|[一二两三四五六七八九十百千]{1,6})(本|个|只|张|件|袋|箱|份|支|瓶|套|枚|辆|册|页|台|块|包|把|杯|双|斤)"
)
_CORRECT_COUNT = re.compile(r"盘点|重数|核对|清点|复核|数错|记错|算错|实际|更正|纠正|准确数字")
_PAST = re.compile(r"原先|原来|一开始|起初|最早|从前|过去|以前|之前")
_PRESENT = re.compile(r"现在|最近|已经|目前|后来|如今|眼下")
_JOINT = re.compile(r"我(?:与|跟|和).{1,8}(?:一起|准备|分别|要|分头|明天|下周|打算|计划|约好|商量|各自)")
_TWO_ACTIONS = re.compile(
    r"^(?:我(?:本人|自己)?|[他她])(?:打算|准备|会|要)?(去|到|住|带|拿|负责|做|坐|买|学|选|点)"
    r"[^，,；;。]{1,16}[，,；;。](?:我(?:本人|自己)?|[他她])(?:打算|准备|会|要)?\1"
)


def same_activity(earlier, text, query):
    if domains(text) & domains(earlier) or substantive_overlap(text, earlier):
        return True
    # 省略主语和宾语时，要求原话和提问都在比较同一类先后明确的活动。
    return bool(
        _PAST.search(earlier)
        and _PRESENT.search(text)
        and re.search(r"爱好|消遣|兴趣|业余", query)
        and re.search(r"爱|喜欢|经常|平常|每周|每天|习惯", earlier)
        and re.search(r"(?:改|换|变)[成为](?:了)?(?:学|练|收集|跑|做|玩|打|看|养|画|读)", text)
    )


def corrected_count(previous, text, query):
    """紧邻的重新计数沿用主语，只联接同一量词、同一事项的用户陈述。"""
    if not (_CORRECT_COUNT.search(text) and re.search(r"多少|几|数量|数目", query)):
        return False
    if (
        "我" not in previous
        or holder(previous)
        or holder(text)
        or re.search(r"你|他|她|对方|别人|大家|我们|咱们|假如|如果|可能|大概|估计", text)
    ):
        return False
    units = _MEASURE.findall(text)
    if len(units) != 1 or units != _MEASURE.findall(previous):
        return False

    # 量词旁的“份没”“件还”并不能说明在说同一件事。
    def actions(s):
        plain = _MEASURE.sub(" ", _CORRECT_COUNT.sub(" ", _GENERIC.sub(" ", s)))
        plain = re.sub(
            r"我|今天|昨天|刚才|最后|记录|还有|还剩|剩下|一共|共计|总共|的是|多少|几个?", " ", plain
        )
        return set(re.findall(r"(?=([\u4e00-\u9fff]{2}))", plain))

    return bool(actions(query) & actions(previous) & actions(text))


def ownership_update(text):
    """用户正在更正上一句属于谁。只有纯陈述才直接确认，提问和请求仍按本轮处理。"""
    raw = usable({"user": text})
    if (
        not raw
        or not holder(raw)
        or _REQUEST.search(raw)
        or re.search(
            r"哪|谁|什么|几点|多少|可否|请|帮|算|[0-9]|几[件箱本张位]|提醒|继续|取消|你还|是不是|能不能|"
            r"再说一遍|记得吗|不记得|给我|写[封条个一句篇]|翻译|解释|复述|换成|只[写给说]|分析|回答|列出",
            raw,
        )
    ):
        return False
    return bool(
        (
            _REATTRIBUTE.search(raw)
            or re.search(
                r"(?:上一句|上句话|刚才那句|前一句|前面那句).{0,8}(?:说的|在说|指的|讲的|指的是)", raw
            )
        )
        and re.search(
            r"不是我|并非我|我(?:本人|个人|自己)(?:是|则|没|不|没有|并|其实|喜欢|忌|能|会|吃|喝|要)", raw
        )
    )


def verified_count(facts, query):
    """只摘取明确复点的单个数量。算差值、查旧数、比较两次和近似值均不直接返回。"""
    if len(facts) != 2 or any(x.get("roles") for x in facts):
        return None
    before, latest = facts
    a, b = before["text"], latest["text"]
    if latest["turn"] != before["turn"] + 1 or not corrected_count(a, b, query):
        return None
    if not re.search(r"最后|最终|现在|目前|实际|核对|复核|盘点|清点|更正|重数", query):
        return None
    if (
        re.search(
            r"[0-9]|之前|以前|原(?:来|先)|最初|上回|两次|分别|合计|先前|差|变化|增加|减少|最多|最少|"
            r"为什么|比较|合起来|又|如果|再|多了|少了|只[给答写说用]|只输出|换算|大写|英文|解释|以及|还要|另外|一开始",
            query,
        )
        or len(re.findall("几|多少", query)) != 1
    ):
        return None
    if re.search(
        r"不是|不对|有误|错了|差不多|多于|少于|至[多少]|超过|不到|大约|约有|左右|多一点|上下|不确定|未确认|"
        r"猜|估|也许|可能|暂定|计划|目标|打算|还要|似乎|还差|[+\-负小半~～]|[0-9][.，,．][0-9]|"
        r"[0-9一二三四五六七八九十百千][多来余万亿]",
        b,
    ):
        return None
    match = _MEASURE.search(b)
    if not match or not re.search(r"(?:多少|几)" + match[1], query):
        return None
    if match.start() and b[match.start() - 1] in "0123456789零一二三四五六七八九十百千万亿点负":
        return None
    # 对“已寄”和“未寄”等相反的统计口径不作猜测。
    if len({bool(re.search(r"未|没|尚欠|还欠", s)) for s in (a, b, query)}) > 1:
        return None
    return match[0]


def trip_pair(items, query):
    """提问同时比较已完成和计划中的出行时，承接相邻两轮的同一个主语。"""
    if (
        len(items) < 2
        or not re.search(r"去过|到过|已经去", query)
        or not re.search(r"准备|计划|打算|想去|要去|接下来", query)
    ):
        return []
    left, right = items[-2:]
    old, new = usable(left), usable(right)
    if not old or not new or _REQUEST.search(old + new) or holder(old + new):
        return []
    if re.search(r"他们|她们|他|她|我们|你|还没去|取消|不去|没能去|不打算|没去过", old + new):
        return []
    if (
        re.match(
            r"^(?:我)?(?:上个?月|上周|前天|昨天|去年|前些天|之前|上次|前阵子)(?:我)?(?:去过|去了?|到)", old
        )
        and "我" in old
        and re.match(
            r"^(?:我)?(?:下个?月|下周|明天|后天|明年|下次|接下来)(?:我)?(?:想|计划|准备|打算|想要|要)去", new
        )
    ):
        return [dict(turn=left["turn"], text=old), dict(turn=right["turn"], text=new)]
    return []


def recall_inputs(items, q, limit=4):
    """对跨主体、跨时段和弱匹配的问题补齐最近的陈述，绝不重播旧的请求。"""
    if not items or limit <= 0 or _WITHDRAW.search(q):
        return []
    if re.match(
        r"^(?:请|麻烦|能否|可以|你|帮我|给我|替我|帮我再|能不能){0,5}(?:介绍|讲一讲|讲讲|讲个|解释|分析|比较一下|推荐一些|说明|总结)",
        q,
    ) and not re.search("我的|记得|我和|我自己|资料|偏好|喜好|习惯|上次说过|我本人", q):
        return []
    another = ask_about_another(items, q, limit)
    if another is not None:
        return another
    prior = select(items, q, limit)
    if not personal_question(q):
        return prior
    if not prior and limit >= 2 and (destinations := trip_pair(items, q)):
        return destinations
    # 先按主题取过的片段用于定位。对于自述和补充条件，整段原文可保留主客体关系。
    chosen = {r["turn"]: dict(r) for r in prior}
    mandatory = set(chosen)
    multiple = bool(_COMPARE.search(q))
    temporal = bool(_TIME.search(q))
    recent = items[-8:]
    statements = [usable(r) for r in recent]
    matches = set()
    for i, (r, s) in enumerate(zip(recent, statements, strict=True)):
        if not s or _REQUEST.search(s):
            continue
        overlap = substantive_overlap(q, s)
        subject = holder(s)
        personal = bool(
            _ACTOR.search(s)
            or re.search(r"我(?:的|会|得|学|负责|养|自己|从|想|要|平时|每|习惯|之前|原来|现在)", s)
        )
        k = r["turn"]
        if i and multiple and recent[i - 1]["turn"] in chosen and _JOINT.search(statements[i - 1]):
            # 上轮给出双方姓名，紧接着用“我……，他/她……”交代各自的行动。
            if _TWO_ACTIONS.search(s) and "我" in s and re.search(r"[他她]", s):
                chosen[k] = {"turn": k, "text": s, "roles": True}
                matches.add(i)
                continue
        if i and recent[i - 1]["turn"] in chosen and corrected_count(statements[i - 1], s, q):
            chosen[k] = {"turn": k, "text": s}
            # 旧数不能占掉刚核对过的新数的名额。
            mandatory.add(k)
            matches.add(i)
            continue
        # 只有提问需要辨别归属时，才把其他人物的资料加入上下文。
        if k in chosen:
            if (multiple and subject or _NEGATIVE.search(s) and not subject) and s != chosen[k]["text"]:
                chosen[k]["text"] = s
            if multiple and subject:
                chosen[k]["roles"] = True
            matches.add(i)
        elif (
            temporal
            and _JOB.search(q)
            and _PAST.search(q)
            and _PRESENT.search(q)
            and _JOB.search(s)
            and _PAST.search(s)
            and personal
            and not subject
        ):
            chosen[k] = {"turn": k, "text": s}
            matches.add(i)
        elif overlap and (
            (multiple and (subject or personal or len(s) < 68))
            or (personal and not subject and (temporal or not prior))
            or (
                not prior
                and subject
                and not holder(q)
                and re.search(r"我(?:自己|手里|本人)?(?:带|买|拿|选|带来|手上|的|家)", q)
                and re.search(r"(?:^|[，,；;。])我(?:自己|本人)?(?:带|买|拿|选|的|家)", s)
            )
            or re.search(r"自己|本人|我给|帮谁|送给|我买", q)
            and re.search(r"给|买|送|我养|我家|我的", s)
        ):
            chosen[k] = {"turn": k, "text": s, "roles": bool(subject or multiple)}
            matches.add(i)
        # “改为、转成、换了”与前句的事实构成一组。若前句主体不清，不能借用别人的更正。
        if i and (temporal or multiple) and _REVISED.search(s):
            earlier = statements[i - 1]
            if (
                earlier
                and not _REQUEST.search(earlier)
                and not holder(earlier)
                and "我" in earlier
                and not subject
                and not re.match(r"^(?:他|她|别人|朋友)", s)
                and (recent[i - 1]["turn"] in chosen or substantive_overlap(s, earlier))
                and same_activity(earlier, s, q)
            ):
                chosen[k] = {"turn": k, "text": s}
                first = recent[i - 1]["turn"]
                chosen[first] = {"turn": first, "text": earlier}
                matches.update([i - 1, i])
    # 问“谁、我还是某人”时，给模型看到双方的事实。回答不能只从恰好命中关键词的那一边猜。
    if multiple and re.search(r"谁|我吗|还是|我跟|我和|我与|两人", q):
        for n in sorted(matches):
            ref = statements[n]
            for i in (n - 1, n + 1):
                if not 0 <= i < len(recent) or i in matches:
                    continue
                text = statements[i]
                if (
                    not text
                    or _REQUEST.search(text)
                    or _REQUEST.search(ref)
                    or len(text) > 120
                    or not (_ACTOR.search(text) or holder(text))
                ):
                    continue
                if holder(ref) != holder(text) and (
                    domains(text) & domains(ref)
                    or substantive_overlap(q, text)
                    or re.search(
                        r"喜欢|爱吃|负责|我.{0,5}学|在学|报名|会做|选的|决定|打算|讨厌|叫作|叫做|习惯|经常",
                        text,
                    )
                ):
                    k = recent[i]["turn"]
                    chosen[k] = {"turn": k, "text": text, "roles": True}
    ordered = sorted(chosen)
    if len(ordered) > limit:
        keep = sorted(ordered, key=lambda n: (n in mandatory, n), reverse=True)[:limit]
        ordered = sorted(keep)
    return [chosen[n] for n in ordered]
