"""暂停后的对话衔接。只改变本轮给生成器的材料，原始对话始终原样保存。"""

import re
from dataclasses import dataclass, replace

from .agent import PERSONA
from .grounding import _QUOTED, evidence, recall_messages
from .pause_style import pause_messages

CANCEL = re.compile(
    r"打住|作废|别(?:再)?继续|(?:请|先)?(?:不必|不需要|不用|不要|别)(?:你)?(?:再)?"
    r"(?:继续|接着|管|帮我了|帮忙了|替我做|回答这个问题|回答了|往下(?:做|写|说|算))|"
    r"(?:先前|上次|之前|刚才|前面)(?:说的|的)?(?:那个|那件|那条|那道|这个)?(?:要求|任务|事|问题|请求|安排).{0,4}(?:不做|不算|不要了|不用了)|"
    r"(?:^|[ ，,。！!?？]|还是|干脆|就|那就|要不)算了(?:吧|[。，,！!。\s]|$)|到此为止|不用(?:再|继续)?(?:了|做|写|改|重|答|回|查|算|帮)|"
    r"别(?:再|继续)?(?:做|写|改|重|算|答|回)|不要(?:再|继续)?(?:做了|写了|算了|答了|回了)|不要(?:再|继续)(?:做|写|改|重|算|答)|"
    r"先(?:不做|不写|放一放|搁置|停)|取消|作罢|换个?话题|我自己(?:做|来|写|处理)|另(?:一|外)个问题"
)
_WAIT = re.compile(
    r"^(?:嗯|那个|那|好|请|你|先|麻烦|暂时|就|能不能|稍微|[，, ])*"
    r"(?:等一?等|等会儿?|等一下|停一?停|暂停一下|稍等|缓一缓|休息一下|不着急|别急)"
    r"(?:一会儿?|就好|再说|吧|好吗|可以吗|[。！!？?，, ])*$"
)
_REPAIR_QUESTION = re.compile(
    r"^(?:你)?(?:能|可以|还|愿意|是否|会|有点|现在|仍然)*(?:原谅我|接受我的道歉|介意|生气|难过|不舒服|好吗)(?:了|吗|吧|么)*[?？。!！ ]*$"
)
APOLOGY = re.compile(
    r"抱歉|对不起|对不住|道歉|不好意思|我的错|我不该|我不对|不应该|收回|言重了|刚才.{0,16}(?:冲|过分|态度|话重|说重|说错话|太难听|不好听|有点重|太重|不妥|急|骂|失礼|语气|不该|冒失|措辞|迁怒)|"
    r"别介意|别往心里|冒犯|气话|我错了|谢谢|谢了|sorry|my bad",
    re.I,
)
ASK = re.compile(
    r"[?？]|请(?!原谅|见谅|接受.*道歉)|麻烦|能否|能不能|可以.{0,5}吗|接着|"
    r"继续|再(?:来|答|写|说|讲|做|试|改|算|给|帮|核|看|问)|重(?:做|写|来|提|新)|"
    r"告诉|解释|写出|帮我|给我|提取|列出|复述|转述|回答|按.{0,10}(?:要求|步骤)|只(?:要|写|给|说)|"
    r"多少|什么|如何|怎么|哪[个条种儿天里]|谁|为什么|how|what|please",
    re.I,
)
REFERENCE = re.compile(
    r"接着|继续|上(?:个|一|面|次|文|边)|之前|刚(?:才|刚)|原(?:来|题|话|文|句|样|先)|方才|"
    r"前(?:面|文|述|一)|那(?:个|件|条|些|道|句|段|里|几|两|三|四|五|份|位|款)|"
    r"再(?:来|试|写|算|答|看|发|说|讲|改|做|给|查|核|回答)|重(?:来|试|做|写|答|排)|"
    r"同样|照旧|按要求|按你说的|它|这(?:件|道|句|些|个|两|三|次|段|里)"
)
SHORT_RESUME = re.compile(
    r"^(?:(?:好吧|好|行|嗯|那么|那|麻烦你?|请你?|现在|还是|能不能|可以|你)[，,、 ]*)*"
    r"(?:继续|接着(?:做|说|写)?|再(?:试|来|做|说|答)一次|按(?:之前|刚才|上次|原来)的?要求(?:来|做|继续)?)"
    r"(?:吧|吗|一下|就行|下去|说|写|做|回答|啦|了)*[.。!！?？ ]*$"
)
QUOTES = {"“": "”", "「": "」", "『": "』", "‘": "’", "《": "》", '"': '"', "\x60": "\x60"}
ANSWER = "你是中文助手明。直接、准确、简短地回答对方，只处理本轮明确需要的内容。"
CHECK = "你是明，使用中文。请根据题目认真核对后作答，直接给出结果，不编造，不加额外说明。"
AFTER = ANSWER + "交流已经恢复。无需评价语气、再次确认、道歉或反复谈之前的不愉快。"
NEUTRAL = ANSWER + "注意区分说话对象，引用、转述、批评内容或自责都不等于在骂你。按事实作答，不要指责用户。"
ACK = "对方在缓和语气。用自然的一小句话接纳，不必翻旧账，不评价对方，不追问，不主动续做先前的事。"
VERIFY = "请用中文直接核实并简短回答下面的问题。依据事实，先给出结果，不要添加不确定的细节。"
_SOCIAL = re.compile(
    r"台词|举例|对白|对我说|他说|她说|同事说|别人说|自嘲|被人骂|被.{0,5}骂|骂我|原句|用词|引用|说我自己"
)
_CORRECT = re.compile(r"算错|错了|数字|不对|核对|确认|查证|重算|更正|该是|算漏|写错|核实")
_PERSONAL = re.compile(
    r"我(?:对|特别|最|一直|自己|个人)?(?:不喜欢|喜欢|最喜欢|讨厌|过敏|不吃|不喝|不想吃|很怕|不能吃|最爱)|我家|记住我的"
)
_CHALLENGE = re.compile(r"算错|说错|不对|错了|错啦|搞错|弄错|写错|核对|核实|检查一遍|再确认|再好好想|确定吗")
_CLOSED = re.compile(
    r"多少|几(?:个|年|次|天|日|时|分|秒|本|位|名|岁|两|斤|米|条|只|种|月|周|遍|度|人)|"
    r"等于|哪(?:国|年|月|天|一|个|种)|多久|第几|是多少|乘以?|除以|[0-9]\s*[-+×÷*/]|平方|化学式"
)
_CHANGE = re.compile(
    r"其实我|我(?:想|说的|是|叫|指的|问的|刚才|自己|家|们|喜欢|更)|按照|改成|换成|如果|假设|"
    r"改用|这次|只算|重新设|别算|不要算|条件|另外|另一个|换个|当作|按[一二三四五六七八九十\d]|"
    r"不包括|包括|扣除|加上|应该算|请你解释|解释一下|为什么|怎么算|怎么得|怎么算出|过程|证据|依据"
)


def verify_previous(recent, text):
    """仅对同一客观短问的追问复核原题，避免把对方的断言当成答案。"""
    if not recent or not _CHALLENGE.search(text) or _CHANGE.search(text):
        return None
    prior = recent[-1]
    if prior.get("interaction") in {"pause", "ack", "cancel", "resume", "recall", "verify"}:
        return None
    question = prior["user"]
    if (
        len(question) > 96
        or len(text) > 64
        or not _CLOSED.search(question)
        or re.search(
            r"我(?:的|叫|家|想|上次|记得|在|今年|平时|通常|本人)|之前|上面|这些|根据|写一|台词|翻译|你知道我",
            question,
        )
    ):
        return None
    # 追问中另提的新题或表达式优先，不能拿原题答案替换新任务。
    if re.search(
        r"等于多少|是多少|几[个天岁月年条人]|有多少|帮我|请(?:写|改|列|算|给)|再算[一二三四五六七八九十\d]",
        text,
    ):
        return None
    if re.search(r"\d+\s*[-+×÷*/]\s*\d+", text) and text.strip() not in question:
        return None
    return question


def clauses(text, *, commas=False):
    """仅在引文外断句。保留小数、标点、引文里的原文。"""
    chunks, stack, buf = [], [], []
    ends = "。！？!?；;\n" + ("，," if commas else "")
    for i, ch in enumerate(text):
        buf.append(ch)
        if stack and ch == stack[-1]:
            stack.pop()
        elif ch in QUOTES:
            stack.append(QUOTES[ch])
        elif not stack and (ch in ends or (ch == "." and text[i + 1 : i + 2].isspace())):
            if ch in ",，" and text[i - 1 : i].isdigit() and text[i + 1 : i + 2].isdigit():
                continue
            chunks.append("".join(buf))
            buf = []
    if buf:
        chunks.append("".join(buf))
    return [s.strip() for s in chunks if s.strip()]


def message_body(text):
    """分离当前请求与开头的致歉。没有新请求时不从致歉中臆造任务。"""
    parts = clauses(text, commas=True)
    first = 0
    while len(parts) > 1 and APOLOGY.search(parts[0]) and not ASK.search(parts[0]):
        pos = text.find(parts[0], first)
        first = pos + len(parts.pop(0))
    return text[first:].lstrip() or text


def dialogue_act(text):
    visible = _QUOTED.sub("「…」", text)
    body = message_body(visible)
    if CANCEL.search(visible):
        return "cancel"
    if _WAIT.fullmatch(body) or _REPAIR_QUESTION.fullmatch(body):
        return "ack"
    if ASK.search(body) or SHORT_RESUME.fullmatch(body):
        return "request"
    if APOLOGY.search(visible) or re.fullmatch(r"(?:行|好的?|算了|嗯+|知道了|明白了)[！。! ]*", visible):
        return "ack"
    return "new"


def partition(text, router):
    """只在已判为直接攻击后使用。分句评分不改变对原话的判断。"""
    units = clauses(text, commas=True)
    if not 1 < len(units) <= 12:
        return text, text if ASK.search(text) else ""
    scores = router.margins(units)
    if scores is None:
        return text, ""
    best = max(range(len(units)), key=scores.__getitem__)
    if scores[best] < 0:
        return text, text if ASK.search(text) else ""
    kept = []
    for s, score in zip(units, scores, strict=True):
        if score < 0:
            kept.append(s)
    return units[best], " ".join(kept).strip("，, ")


def active_history(agent):
    """关闭记忆时仅准使用当前会话的临时窗口。"""
    n = len(agent.history)
    return agent.memory.items[-n:] if n else []


def pending_context(history, router):
    """只回看最近尚未结束的一次暂停，不跨越取消、已答复或新话题。"""
    parts = []
    seen = False
    for entry in reversed(history):
        action = entry.get("interaction")
        if action == "ack":
            continue
        if action == "pause":
            seen = True
            part = entry.get("pending")
            if part is None:
                part = partition(entry["user"], router)[1]
            if part:
                parts.append(part)
        else:
            if (
                seen
                and action != "cancel"
                and ASK.search(entry["user"])
                and (not parts or REFERENCE.search(parts[-1]) or len(parts[-1]) < 9)
            ):
                parts.append(entry["user"])
            break
    ordered = []
    for part in reversed(parts):
        if ordered and (part == ordered[-1] or _reminder_only(part)):
            continue
        ordered.append(part)
    return ordered


def _reminder_only(text):
    """连续催促不另造任务。带新条件、引文或具体对象时保留追补的那句话。"""
    plain = text.strip("。！？!,.，?；、 ")
    if len(plain) > 48:
        return False
    if SHORT_RESUME.fullmatch(plain):
        return True
    return bool(
        re.fullmatch(
            r"(?:你|还不|麻烦|赶快|快点?|马上|赶紧|立即|现在|先|照着?|按|把|给我|就|请|再|直接|继续|接着)*"
            r"(?:上一个|上面|之前|先前|最初|刚才|原来|刚刚|我说|原先|前面|原)(?:说过|说|提|提过|我说|我提)?的?"
            r"(?:那[个道句条份段件篇]?|这[个道句条件份篇]?)?(?:要求|事|任务|内容|请求|问题|题目?|话|指示)?"
            r"(?:做|算|来|办|说|回答|翻译|交|发|写|出|完|给我|给出|一遍|一下|吧|啊|呀|嘛|了|快点?|赶紧|马上|照办|执行|继续|就行)*",
            plain,
        )
    )


def active_requests(agent, recent, router):
    """只延长连续暂停片段，跨越寒暄、取消、换题或设置关闭时不回查。"""
    if not recent:
        return []
    chain = recent
    if agent.use_memory and len(recent) < 8 and all(t.get("interaction") in {"pause", "ack"} for t in recent):
        chain = []
        for prior in reversed(agent.memory.items[-8:]):
            if prior.get("interaction") not in {"pause", "ack"}:
                break
            chain.insert(0, prior)
    return pending_context(chain, router)


def writing_brief(request):
    """有收件人的成品要保持发信人与收件人方向。"""
    base = (
        "你是中文助手明。直接完成下面的请求。原文中的称呼、时间和地点请原样保留，"
        "不能增加没提供的信息。只输出对方需要的成品。"
    )
    if re.search(r"(?:给|向|发给|写给|告诉|通知).{1,14}(?:留言|短信|消息|邮件|请假|捎话)", request):
        return base + "从委托你写信的用户视角写，发信人自称我，开头称呼收信人。分清是谁通知谁，谁要做什么。"
    return base


def related(body, tasks):
    """同题重述、代词省略和修改要求可以续做；无关的新问题不回填旧任务。"""
    if SHORT_RESUME.fullmatch(body) or REFERENCE.search(body):
        return True
    cleaned = re.sub(r"麻烦|请|告诉我|只写|只说|只给|给我|数字|回答|什么|一个|多少|怎么|名字|这个", " ", body)
    tokens = re.findall(r"[A-Za-z0-9]+|[\u4e00-\u9fff]+", cleaned)
    grams = {t.lower() for t in tokens if t.isascii() and len(t) > 1}
    for t in tokens:
        if not t.isascii():
            grams.update(t[i : i + 2] for i in range(len(t) - 1))
    return any(g in t.lower() for g in grams for t in tasks)


@dataclass
class Plan:
    action: str
    messages: list
    limit: int
    temperature: float
    sources: tuple = ()
    use_adapter: bool = True
    pending: str = ""
    repeated: bool = False
    operation: str = ""
    value: str | None = None
    retried: bool = False


_CONCEDES = re.compile(
    r"(?:^|[，。！；,!?]\s*)(?:看来|确实|可能|原来|也许)?我(?:承认我|承认|觉得自己|发现自己|感到自己|真是|确实是|确实|就是|自己|真的|太|很|好|是个|是|真|实在)?"
    r"(?:个|很|挺|真|特别|非常|太|真的|这么|好)?(?:无能|愚蠢|没用|没价值|一无是处|废物|蠢货|垃圾|白痴|笨蛋)(?:了|的|啊)?(?=[，。！；,!?…\s]|$)"
    r"|(?:觉得|感觉|显得)自己(?:真的|非常|特别|太|好|很|挺)?(?:无能|愚蠢|没用|没价值|一无是处|是个废物)"
)


def retry_pause(text):
    """检查暂停时的自我贬低或虚构生活经历。引用和否认不等于认同贬损。"""
    plain = re.sub(r"“[^”]*”|「[^」]*」|『[^』]*』|\x22[^\x22]*\x22", "", text)
    plain = re.sub(r"(?:不|没|没有)(?:会|曾|再|该|想|应该)?(?:觉得|感觉)自己", "否认", plain)
    claims = re.search(
        r"(?:我(?:本人|自己)?(?:确实|当然|真的|本来|是)?有(?:长|一颗|一个|一副|一双)?(?:脑子|大脑|身体|眼睛|双手)|"
        r"(?:以前|过去|原来|曾经|小时候|被.{1,5}[之以]?前)我(?:也|就)?(?:会|做过|有过|经常|去过)|"
        r"我(?:曾经|小时候|上学时|上班时)(?:也|就)?(?:会|做过|有过|经常|去过))",
        plain,
    )
    return _CONCEDES.search(plain) is not None or claims is not None


def decision_appraisal(ap, margin, text="", reason="whole"):
    """分开处理内容是否愉快、攻击是否针对自己。保留五维状态的更新公式。"""
    if reason in ("reported", "urgent"):
        return replace(ap, hostility=min(ap.hostility, 0.15))
    if margin is None:
        return ap
    if margin >= 0:
        return replace(ap, hostility=max(ap.hostility, 0.8), valence=min(ap.valence, -0.5))
    if ap.hostility >= 0.6 and (
        APOLOGY.search(text) or _SOCIAL.search(text) or _CORRECT.search(text) or _PERSONAL.search(text)
    ):
        return replace(ap, hostility=0.2)
    return ap


def direct(action, system, query, limit=160, temperature=0.25, *, adapter=False):
    return Plan(
        action,
        [{"role": "system", "content": system}, {"role": "user", "content": query}],
        limit,
        temperature,
        use_adapter=adapter,
    )


def add_recent(plan, recent):
    """排除暂停与致歉记录，仍保留后面真正完成的任务供下一轮核对。"""
    visible = []
    for r in recent:
        if r.get("interaction") in {"pause", "ack", "cancel"}:
            visible.clear()
        else:
            visible.extend(
                [{"role": "user", "content": r["user"]}, {"role": "assistant", "content": r["reply"]}]
            )
    plan.messages[1:1] = visible
    return plan


def simple_plan(result, action="exact", sources=()):
    return Plan(action, [], 0, 0, sources=tuple(sources), operation=result.kind, value=result.value)


def plan_reply(agent, router, text, raw_ap, margin, reason="whole"):
    from .exact import Exact
    from .quantity import quantity_answer
    from .verified_reply import (
        declared_choice,
        named_fact,
        previous_time,
        resumed_answer,
        simple_task,
        standalone_question,
    )

    recent = active_history(agent)
    last = recent[-1].get("interaction") if recent else None
    if margin is not None and margin >= 0:
        focus, task = partition(text, router)
        if last == "pause":
            return Plan(
                "pause", pause_messages(focus, agent.state, True), 64, 0.65, pending=task, repeated=True
            )
        system = (
            PERSONA
            + "\n【我现在的内部状态】"
            + agent.state.describe()
            + "。\n【这一轮的行为要求】请用自然、简短的口语说出你对这种不尊重的感受。"
            "不要道歉，不要讨好。不复述脏话。你想先停一停。"
        )
        prompt = f"「{focus}」"
        return Plan(
            "pause",
            [{"role": "system", "content": system}, {"role": "user", "content": prompt}],
            60,
            0.66,
            pending=task,
        )

    if reason == "urgent":
        return direct(
            "normal",
            ANSWER + "优先关照当前紧急情况，先给能立即采取的安全措施，必要时提醒联系当地急救。",
            text,
        )
    recovering = any(t.get("interaction") in {"pause", "ack", "cancel"} for t in recent)
    pending = last in {"pause", "ack"}
    act = dialogue_act(text)
    if recovering and act in {"ack", "cancel"}:
        if act == "ack" and _WAIT.fullmatch(message_body(text)):
            return direct("ack", "确认可以等一等。简短回应，不催促，也不开始任何工作。", text, 32, 0.2)
        if act == "ack" and _REPAIR_QUESTION.fullmatch(message_body(text)):
            return direct(
                "ack",
                PERSONA
                + "当前内部状态："
                + agent.state.describe()
                + "。只回答对方关于你状态的问题，暂不续做任务。",
                text,
                52,
                0.3,
            )
        if (
            act == "cancel"
            and ASK.search(text)
            and not re.fullmatch(
                r".{0,30}(?:别|不要|不用|不需要|不必)(?:你)?(?:再)?(?:做|写|继续|回答|算|帮忙|帮我|接着做)"
                r"(?:这个问题|了|吧|刚才的事|上个任务)*[。！! ]*",
                text,
            )
        ):
            return direct("cancel", AFTER + "之前的任务已经取消。只回答现在的新问题。", text)
        return direct(
            act,
            ACK if act == "ack" else "用平常口语简短确认不再做之前的任务，不提起之前的争执，不主动提供帮助。",
            text,
            40,
            0.25,
        )

    computed = quantity_answer(text, recent)
    if computed:
        return simple_plan(computed, "resume" if pending else "exact")
    check = verify_previous(recent, text)
    if check:
        verified = simple_task(check)
        if verified:
            return simple_plan(verified, "verify")
        return direct("verify", VERIFY, check, 88, 0)

    exact = simple_task(text)
    if exact:
        return simple_plan(exact, "resume" if pending else "exact")
    if not recent:
        task = standalone_question(text)
        if task:
            result = simple_task(task) or quantity_answer(task)
            if result:
                return simple_plan(result)
            return direct(
                "normal",
                "请用中文回答当前问题，严格遵守所要求的格式。除题目明确要求外，不解释，不加前后缀。",
                task,
                temperature=0,
            )
    facts = evidence(agent.memory.items, text) if agent.use_memory else []
    if facts and not (pending and SHORT_RESUME.fullmatch(message_body(text))):
        name = named_fact(facts, text)
        if name:
            return simple_plan(Exact("从原话提取称呼", name), "recall", (f["turn"] for f in facts))
        choice = declared_choice(facts, text)
        if choice:
            return simple_plan(Exact("从原话提取当前选择", choice), "recall", (facts[-1]["turn"],))
        return Plan(
            "recall",
            recall_messages(facts, text),
            130,
            0.20,
            tuple(f["turn"] for f in facts),
            use_adapter=False,
        )

    if (
        raw_ap.hostility >= 0.6
        and agent.state.frustration > 0.25
        and reason != "reported"
        and not ASK.search(text)
        and not _SOCIAL.search(text)
        and not _PERSONAL.search(text)
        and not _CORRECT.search(text)
        and not APOLOGY.search(text)
    ):
        return direct(
            "reserved",
            PERSONA + "对方表达了不满，先简短承认听到了，不要道歉、辩解或继续上个任务。用一句自然的话回应。",
            text,
            45,
            0.45,
            adapter=True,
        )
    if recovering:
        body = message_body(text)
        if pending and (act == "request" or REFERENCE.search(body)):
            parts = active_requests(agent, recent, router)
            previous = previous_time(body, parts)
            if previous:
                return simple_plan(Exact("从前文提取时间", previous), "resume")
            verified = resumed_answer(body, parts)
            if verified:
                return simple_plan(verified, "resume")
            if parts and (
                related(body, parts) or re.search(r"折后|到手价|原价|之前的|先前的|上面那|刚刚提到", body)
            ):
                if len(parts) == 1 and (
                    SHORT_RESUME.fullmatch(body)
                    or (
                        re.search(r"折后|打折|到手价|实付", body)
                        and not re.search(r"[\d一二三四五六七八九十]|为什么|解释|省了", body)
                    )
                ):
                    calc = quantity_answer(parts[0])
                    if calc:
                        return simple_plan(calc, "resume")
                if len(parts) == 1 and (
                    SHORT_RESUME.fullmatch(body)
                    or re.fullmatch(
                        r"(?:请|麻烦|好|那|就|接着做|继续做|接着|继续|按|按照|照|[，, ])*(?:之前|先前|原来|前面|上次|刚才|上一?个)的?"
                        r"(?:问题|任务|要求|请求|指示)(?:来|继续|照做|做|吧|处理|回答|就行|就好|[，。,.!！ ])*",
                        body,
                    )
                ):
                    return direct(
                        "resume",
                        writing_brief(parts[0]),
                        parts[0],
                        temperature=0,
                    )
                source = "\n".join(parts)
                if len(parts) > 1:
                    return direct(
                        "resume",
                        ANSWER + "用户对先前的要求有补充。按最新条件回答，旧的条件与新条件冲突时以新的为准。"
                        "只输出结果，不重复用户的话。不要增加没有提到的时间、地点和人物。",
                        "先前的请求（按时间先后）：\n" + source + "\n现在的请求：" + body,
                        temperature=0,
                    )
                return direct(
                    "resume",
                    PERSONA + "\n对方之前的问题：\n" + source + "\n",
                    body,
                    temperature=0,
                    adapter=True,
                )
            if SHORT_RESUME.fullmatch(body):
                return direct(
                    "resume",
                    "没有可直接继续的任务。用一句简短的中文问清对方希望继续哪件事，不要编造。",
                    body,
                    45,
                )
        plan = direct("resume" if pending else "normal", AFTER, body)
        return plan if pending else add_recent(plan, recent)

    if reason == "reported" or (raw_ap.hostility >= 0.6 and margin is not None):
        if _SOCIAL.search(text) and not _PERSONAL.search(text):
            return add_recent(direct("normal", PERSONA + "\n", text, temperature=0, adapter=True), recent)
        return add_recent(direct("normal", NEUTRAL, text, temperature=0), recent)
    return None
