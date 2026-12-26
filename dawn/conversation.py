"""暂停后的对话衔接。只改变本轮给生成器的材料，原始对话始终原样保存。"""

import re
from dataclasses import dataclass, replace

from .agent import PERSONA
from .grounding import _QUOTED, recall_messages
from .recall_prompt import messages as memory_messages
from .user_facts import answering_mode
from .evidence_pairs import (
    needs_binding,
    recall_inputs as select_facts,
    restriction_mode,
)
from .pause_style import pause_messages

CANCEL = re.compile(
    r"(?:不要|别|不用|不必)(?:帮我|给我|再帮我)?(?:算|做|写|答|说|回复|继续)(?:这[个道件条份句]|刚才|之前|上[个一]|原来|那[个道件条份句])|"
    r"(?:撤销|撤消|不算了|不做了|别做了|不用再?帮(?:忙|我|你|他|她)|不必再做|不必再算|先放下|先放到一边|不谈了)|"
    r"打住|作废|别(?:再)?继续|(?:请|先)?(?:不必|不需要|不用|不要|别)(?:你)?(?:再)?"
    r"(?:继续|接着|管|帮我了|帮忙了|替我做|回答这个问题|回答了|往下(?:做|写|说|算))|"
    r"(?:先前|上次|之前|刚才|前面)(?:说的|的)?(?:那个|那件|那条|那道|这个)?(?:要求|任务|事|问题|请求|安排).{0,4}(?:不做|不算|不要了|不用了)|"
    r"(?:^|[ ，,。！!?？]|还是|干脆|就|那就|要不)算了(?:吧|[。，,！!。\s]|$)|到此为止|不用(?:再|继续)?(?:了|做|写|改|重|答|回|查|算|帮)|"
    r"别(?:再|继续)?(?:做|写|改|重|算|答|回)|不要(?:再|继续)?(?:做了|写了|算了|答了|回了)|不要(?:再|继续)(?:做|写|改|重|算|答)|"
    r"先(?:不做|不写|放一放|搁置|停(?!一?下|一会|一?停))|取消|作罢|换个?话题|我自己(?:做|来|写|处理)|另(?:一|外)个问题"
)
_WAIT = re.compile(
    r"^(?:嗯|那个|那|好|请|你|先|麻烦|暂时|就|能不能|稍微|[，, ])*"
    r"(?:等一?等|等会儿?|等一下|停一?停|暂?停一?下|停一会儿?|稍等|缓一缓|休息一下|不着急|别急)"
    r"(?:一会儿?|就好|再说|吧|好吗|可以吗|[。！!？?，, ])*$"
)
_REPAIR_QUESTION = re.compile(
    r"^(?:你)?(?:能|可以|还|愿意|是否|会|有点|现在|仍然)*(?:原谅我|接受我的道歉|介意|生气|难过|不舒服|好吗)(?:了|吗|吧|么)*[?？。!！ ]*$"
)
# “刚才、之前”等词常出现在回顾和致歉里。只有当前轮明确提问或要求动作才恢复。
_REGRET = re.compile(
    r"(?:^|[，,。！! ])(?:我(?:刚才|方才|刚刚|之前|前面|上一句)?|刚才我|方才我|前面我)"
    r"(?:说|讲|说过|脱口而出)?的?(?:那些|这句|这段|那句|那段|这种|这番|那番)?话"
    r"(?:真的|确实|实在|有点|太|很|有些|挺|挺不|过于){0,3}"
    r"(?:伤人|难听|过分|刻薄|冒犯|恶劣|不礼貌|重|不中听|冲)(?:了|了点|了些)?(?=[，,。！？!? ]|$)|"
    r"(?:我|刚才|刚刚|之前|前面).{0,8}(?:讲话|说话|说得|讲得|措辞)(?:有点|太|很|实在太)?(?:刻薄|冲了|尖刻|伤人|过分|难听|难听了)|"
    r"(?:我|刚才|前面|刚刚|那句话).{0,12}(?:说|说的|说得|表达得|讲得|讲的|做得)(?:太|有点|稍微|非常|实在|很|不太|有些){0,2}(?:不合适|重了|刻薄|不妥|冒犯|不客气|过头|过分|伤人|恶劣)|"
    r"(?:我|上句|前面|先前|刚才|那句话|这一句|上回|这话).{0,10}(?:说|讲|骂|表达|口气|用词)(?:得|的|得有点|话|得太|得不够)?"
    r"(?:重了|过分|刻薄|狠了|有点冲|过火|难听|不合适|没礼貌|太直|伤人|不好听|太毒|过头|唐突|不礼貌|不够好|失礼|不妥|太重|太狠|太冲)|"
    r"无礼|唐突|鲁莽|粗鲁|无理|没规矩|过激了|失态|出言不逊|不(?:太|够|怎么|大)?(?:客气|尊重|友好|妥当|恰当|中听|得体)|"
    r"(?:我|咱们|让人|刚才|刚刚|之前|前面).{0,12}(?:缓缓|缓一缓|缓一下|平复|消消气|歇一会|缓口气|太冒昧|太激动|失去理智)|"
    r"没(?:有)?礼貌|不(?:太|够)?礼貌|[没不]分寸|太过[头分]|有点过[头分]|失礼|有失妥当|欠妥|"
    r"(?:我|上次|刚才|方才|刚刚|前面|之前).{0,14}(?:语气|态度|口气|措辞|口吻|言辞|说法|说话|情绪)"
    r".{0,6}(?:不(?:太|够)?好|不对|太差|过重|太重|不当|不合适|不好听|欠佳|恶劣|冲|急|差了|过激|激动|过火|重了|太凶|过分|冒犯|伤人|不好意思|不应该|失控|有问题|化了)|"
    r"(?:怪我|是我的问题|我的责任|是我的错|我有不对|我有错|我不该|我也不该|不够尊重|不尊重你|没尊重你|"
    r"我向你致歉|给你添麻烦|让你为难|收回.{0,8}(?:那句|之前|刚才)|不该那样|不应该那样|我(?:会|以后会)注意|"
    r"我(?:刚才|之前|方才)?.{0,4}(?:太凶|太急|太冲|过火|说得重|没控制好|态度差|太着急|有些冒失)|"
    r"(?:我们|咱们|你我).{0,6}(?:缓缓|歇一歇|冷静|停一下|缓一缓))"
)
_SOCIAL_CHECK = re.compile(
    r"(?:我|你|您|刚才|刚刚|上次|前面|方才|之前|那句话|是不是|有没有|会不会|当时|请).{0,40}"
    r"(?:冒犯|原谅|介意|生气|难受|难过|受伤|不舒服|态度.{0,5}差|你的感受|你的心情|你现在的感受|谅解|见谅|"
    r"给你添麻烦|伤害了你|伤到你|让你为难|(?:为什么|干嘛|何必).{0,6}(?:催|逼|为难)你)"
)
_NONREQUEST = re.compile(
    r"给(?:您|你)(?:添|带来|造成)?(?:了)?麻烦|麻烦(?:你|您)?了|请(?:你|您)?(?:原谅|见谅|谅解|接受.{0,4}道歉|别介意)|"
    r"(?:我|这次|刚才|之前)(?:是|只是|想|在|是想|本来想)?(?:请|让|麻烦)(?:了)?(?:你|您).{0,14}(?:的时候|的事|那件事|很抱歉)|"
    r"我(?:刚才|那时|之前|当时|刚刚|刚才也|本来)?(?:不该|不应该|不想|不会|不能)再?(?:要求|催着?|让|叫|逼|麻烦)你[^，。？！,!?]{0,30}|"
    r"(?:刚刚|之前|刚才|上次|那时|当时)(?:我)?(?:曾经|曾|也|想|一直|又)?(?:让|逼|催|要求|叫)你[^，。？！,!?]{0,32}|"
    r"(?:我|前面|之前|刚才).{0,5}(?:说了|说的|喊的|要求的)「…」"
)
_DIRECT_REQUEST = re.compile(
    r"(?:改成|换成|改为|改用|换掉).{1,18}(?:再写|写一|处理|计算|重算|重来|发我)|"
    r"我(?:想|希望)(?:要|知道|了解|看|听|你)|能(?:否|不能)|劳烦|请你|拜托|接下去|重算|复核|再核算|"
    r"(?:把|将).{1,30}(?:写|给|说|列|改|读|做|重|介绍|解释|换|翻|发|抄|补|整理|提取|算)|"
    r"照(?:着|原|旧)|按(?:原来|原先|前面|先前|刚才|之前|上次).{0,16}(?:来|做|算|写|说|办)|"
    r"(?:之前|前面|先前|上次|原来|刚才|那[个次件条道句]).{0,16}(?:呢|吗)(?:[，。！?？!, ]|$)"
)
APOLOGY = re.compile(
    r"抱歉|对不起|对不住|道歉|不好意思|我的错|我不该|我不对|不应该|收回|言重了|刚才.{0,16}(?:冲|过分|态度|话重|说重|说错话|太难听|不好听|有点重|太重|不妥|急|骂|失礼|语气|不该|冒失|措辞|迁怒)|"
    r"别介意|别往心里|别(?:太)?放在心上|冒犯|气话|我错了|谢谢|谢了|sorry|my bad",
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
    r"接着|继续|上(?:个|一|面|次|文|边)|之前|刚(?:才|刚)|最初|原(?:来|题|话|文|句|样|先|要求|任务)|方才|"
    r"前(?:面|文|述|一)|那(?:个|件|条|些|道|句|段|里|几|两|三|四|五|份|位|款)|"
    r"再(?:来|试|写|算|答|看|发|说|讲|改|做|给|查|核|回答)|重(?:来|试|做|写|答|排)|"
    r"同样|照旧|按要求|按你说的|它|这(?:件|道|句|些|个|两|三|次|段|里)"
)
SHORT_RESUME = re.compile(
    r"^(?:(?:我(?:已经)?(?:想好|考虑好|准备好)了|好吧|好|行|嗯|那么|那就|那|麻烦你?|请你?|现在|还是|能不能|可以|你)[，,、 ]*){0,8}"
    r"(?:继续|接着(?:做|说|写)?|再(?:试|来|做|说|答)一次|"
    r"(?:按|照|按照)(?:(?:之前|刚才|上次|原来|最初|前面)的?要求|原要求)(?:来|做|继续)?|"
    r"(?:按|照|按照)(?:之前|刚才|上次|原来|最初|前面)(?:我|你)?说的(?:做|办|来|继续))"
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
    for part in parts[:-1]:
        # 剥离仅复述情绪的开场。否定、操作条件和数据都留给当前的任务。
        plain = _NONREQUEST.sub("", part)
        social = _REGRET.search(part) or _REPAIR_QUESTION.fullmatch(part) or _SOCIAL_CHECK.search(part)
        if not (social or APOLOGY.search(part) or _WAIT.fullmatch(part)):
            break
        if _QUOTED.search(part) or re.search(
            r"\d|改成|换成|调整为|实际|不要再|作废|取消|每[个箱包盒]|应该是", part
        ):
            break
        if (ASK.search(plain) or _DIRECT_REQUEST.search(plain)) and not _REPAIR_QUESTION.fullmatch(part):
            break
        first = text.find(part, first) + len(part)
    return text[first:].lstrip() or text


def dialogue_act(text):
    visible = _QUOTED.sub("「…」", text)
    body = message_body(visible)
    if CANCEL.search(visible):
        return "cancel"
    if waiting(visible) or waiting(body) or _REPAIR_QUESTION.fullmatch(body):
        return "ack"
    # 把问候、道歉和回顾中提及的指令排除，仅看新提出的请求。
    # “刚才不该催你继续算。现在请重算。”仍可由第二句明确恢复。
    social = bool(
        re.search(
            r"(?:之前|上次|前面|方才|刚才|那时|刚刚|当时).{0,18}(?:应该|本该|本应|不该|要是|可以).{0,10}"
            r"(?:换.{0,4}说法|换.{0,4}语气|好好说|礼貌|说得.{0,7}点|注意.{0,4}措辞|客气)",
            visible,
        )
    )
    for piece in clauses(body, commas=True):
        if _SOCIAL_CHECK.search(piece) or _REPAIR_QUESTION.fullmatch(piece):
            social = True
            continue
        rest = _NONREQUEST.sub("", piece)
        if SHORT_RESUME.fullmatch(rest) or ASK.search(rest) or _DIRECT_REQUEST.search(rest):
            return "request"
    if (
        social
        or APOLOGY.search(visible)
        or _REGRET.search(visible)
        or re.fullmatch(r"(?:行|好的?|算了|嗯+|知道了|明白了)[！。! ]*", visible)
    ):
        return "ack"
    return "new"


def waiting(text):
    if len(text) > 140:
        return False
    if re.fullmatch(
        r"(?:让我|我|给我|咱们)(?:当前|这会儿|现在|还|先|得|需要|要|再|想|暂时){0,4}"
        r"(?:想一想|缓一缓|缓缓|消化一下|想想|考虑一下|冷静一下|静一静|停一会儿|歇一歇|整理思路|想一下)(?:再说|再决定|吧|好不好|好吗|[!！?？。 ])*",
        text,
    ):
        return True
    if _WAIT.fullmatch(text) or re.fullmatch(
        r"(?:请|麻烦|先|你|你先)?(?:给我|让我|容我)(?:一?点时间|一会儿|几分钟|一点空隙)?"
        r"(?:缓缓|想想|缓一缓|慢慢想|冷静|歇一歇|考虑|理清|整理|平复|休息)(?:一?下|一会儿?|下|再说|思路|情绪|吧|[，, 。！!])*",
        text,
    ):
        return True
    parts = clauses(text, commas=True)
    if len(parts) < 2 or not any(_WAIT.fullmatch(p) for p in parts):
        return False
    return all(
        _WAIT.fullmatch(p)
        or re.fullmatch(
            r"(?:我|让[我他她]|咱们|我们)(?:还在|还得|还没|正在|想再|先|再|想要|想|需要|得|没)?"
            r"(?:想|考虑|盘算|犹豫|检查|斟酌|捋一捋|准备|想想|想清楚|冷静|琢磨|缓一缓|缓口气)"
            r"(?:好|明白|一下|下|一会儿?|清楚|清楚了|想|考虑|思路|吧|好了|呢|措辞|完|[。！!，, ]){0,6}",
            p,
        )
        or re.search(
            r"^(?:我|让我|咱们|我们|给我|先让|容我|还是|现在).{0,16}(?:一下|一会儿?|缓缓|缓口气|想想|思路|冷静|点时间|再说|稍后|休息|消化|慢慢来|静静)",
            p,
        )
        and not re.search(r"翻译|写|告诉|继续|接着|重算|换成|回答|查|给出|计算|[0-9]", p)
        for p in parts
    )


def replacement_request(text):
    """仅将明确取消的旧任务排除，保留同一条里独立提出的新要求。"""
    if len(text) > 360 or not CANCEL.search(_QUOTED.sub("", text)):
        return None
    units = clauses(text, commas=True)
    old = [i for i, piece in enumerate(units) if CANCEL.search(_QUOTED.sub("", piece))]
    if not old or len(units) == 1:
        return None
    new = []
    for i, piece in enumerate(units):
        visible = _QUOTED.sub("…", piece)
        if i in old:
            continue
        if re.search(
            r"不[用做需要必想]|不是|不得|别(?:做|算|写|改|帮|再|给|替|将|把|说|回答)|停止|取消|撤销|不要|不准|只是举例|本来|原先|如果|假如|是否|不用了|不继续|不请|不打算|不希望|不允许|我没叫|没让|没有让|没有叫",
            visible,
        ):
            continue
        head = re.match(
            r"^(?:我想|改成|改为|换成|改问|这次(?:我想|改为|是|要)?|现在(?:改为|要)?|另(?:外|一)|新(?:的|问题)(?:是)?|接下来|改用|那就|再问|请问|请|麻烦|帮我)",
            visible,
        )
        explicit = re.search(
            r"请|先把|换成|给我|告诉我|帮我|用.+改写|写(?:一|个|首|篇)|算一下|是多少|[0-9]+\s*[-+÷×*/加减乘除]\D{0,2}\s*[0-9]+",
            visible,
        )
        if (head or i > old[-1]) and explicit:
            if re.fullmatch(
                r"(?:现在|请|麻烦|再|改为|帮我|你|重新|再来|重|改)*(?:算|做|写|翻译|说|看|答|回复)(?:一遍|一次|吧|下|一下|就行|[。？！!？. ])*",
                visible,
            ):
                continue
            if re.search(
                r"之前|原先|原来的|那道|那件|这个任务|那件事|上一|那句|刚才|记得|不做|提醒我做|我自己|解释一下为什么|上次",
                visible,
            ):
                continue
            new.append(piece)
    if len(new) != 1:
        return None
    return re.sub(r"^(?:这次|现在|新题|新问题|改成|改为)(?:改为|用|是|要)?[：:,， ]*", "", new[0]).strip(
        " ，,"
    )


def current_request(text):
    """只丢弃已经判断为缓和的完整前句。保留请求中的修改、新条件和同时提出的问题。"""
    parts = clauses(text)
    first = 0
    # 按整句匹配，“刚才口气不好，我已经改到八点”不能丢掉八点。
    for prior in parts[:-1]:
        if _QUOTED.search(prior) or re.search(
            r"\d|变更|调整为|(?:改|换)(?:成|为|到|用)|请.{0,4}(?:写|算|改|给)|条件|每(?:个|件|次|箱|份)|"
            r"不(?:用|要|必|再)|保留|加上|按照|因为|地点|时间|减少|增加|换个|不是|明天|昨天|周[一二三四五六日天]",
            prior,
        ):
            break
        if dialogue_act(prior) != "ack":
            break
        first = text.find(prior, first) + len(prior)
    return message_body(text[first:].lstrip())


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
                task = _without_hurry(part)
                if task:
                    parts.append(task)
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


_HURRY = re.compile(
    r"^(?:你|给我|快|赶紧|赶快){0,2}(?:别磨蹭|别拖拉|别废话|快一点|快点|赶紧的|动作快点)(?:了|啊|吧|呀)*[，,。！？!?\s]*$"
)


def _without_hurry(text):
    """只去掉前后独立的催促。引文和任务正文里的口气照原样保留。"""
    parts = clauses(text)
    if len(parts) == 1:
        return "" if _HURRY.fullmatch(text.strip()) else text
    if _HURRY.fullmatch(parts[0]):
        return text[text.find(parts[0]) + len(parts[0]) :].strip()
    if _HURRY.fullmatch(parts[-1]):
        return text[: text.rfind(parts[-1])].strip()
    return text


def _reminder_only(text):
    """连续催促不另造任务。带新条件、引文或具体对象时保留追补的那句话。"""
    plain = text.strip("。！？!,.，?；、 ")
    if len(plain) > 48:
        return False
    if SHORT_RESUME.fullmatch(plain):
        return True
    if re.fullmatch(
        r"(?:快|赶紧|马上|快点|现在|你|还不|立刻|给我|麻烦|请|立即|就|抓紧|直接|接着|重新){1,8}(?:写|算|做|干|照做|弄|继续)(?:出来|完成|一下|完|好|吧|呀|啊|啦|一遍|一次|下去)*",
        plain,
    ):
        return True
    if re.fullmatch(
        r"(?:要|叫|让|催|说了让)你(?:做|干|写|说|改|算|答|发|办)(?:你|就|让你|还不|赶快|快点?|立刻|现在|马上|直接|照|给我){0,6}"
        r"(?:做|干|写|说|改|算|答|发|办)(?:好|了|完|啊|呀|吧|出来)*",
        plain,
    ):
        return True
    # 没有新宾语或条件的催促，不覆盖最初的任务。按词一次扫描，不做嵌套重复匹配。
    if not (REFERENCE.search(plain) or re.search(r"原(?:题|任务|要求|请求)", plain)):
        return False
    if re.search(
        r"改成|改为|改到|换|别做|别写|别给|不要|不用|再加|新的|前提|不再|只写|只说|只给|只要", plain
    ):
        return False
    return not _PRESSURE_WORDS.sub("", plain)


_PRESSURE_WORDS = re.compile(
    r"那个|这个|这么|那么|那件事|这件事|一点|你|我|这|那|都|还|连|也|就|把|现在|立刻|马上|立即|"
    r"赶快|快点?|赶紧|别磨蹭|到底|又|从前|原来|原先|之前|前面|上面|先前|刚才|刚刚|上一个|上一|最初|请|麻烦|"
    r"题目|问题|内容|任务|要求|请求|东西|结果|答案|照办|照着?|要|先|按|原|题|句|条|的|做|给|来|写|改|说|发|"
    r"交|算|拿|出|完|回答|翻译|继续|执行|接着|直接|再|一遍|一下|行不行|不会|不行|不了|不能|不|能|好|"
    r"吗|啊|呀|呢|了|吧|嘛|[，,。？！!?\s]"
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
        return (
            base + "用户是发信人，自称我。开头称呼收信人。若是告知对方自己的安排，"
            "务必用第一人称说清自己准备去做的事，不能变成请收信人去做。"
        )
    if re.search("感谢|感激|道谢|致谢|感谢信", request):
        return base + "称呼当事人，直接说出感谢的具体原因，保留请求中提到的动作和对象，不要泛泛地说感谢帮助。"
    if re.search(r"改写|改成|重写|改得|改为|换种说法", request):
        return base + "需要输出修改后的新句子，不能把要求本身再抄写一次。"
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
    recall_engine: str = ""
    manual: bool = False
    recipient: str = ""
    draft_day: str = ""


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


def draft_plan(original, body):
    """先确定原任务确实需要恢复，按用户指定的收件人开头，模型写正文。"""
    from .draft import day_only, recipient, greeting_request

    name = recipient(original)
    if not name or not greeting_request(body):
        return None
    for kind in ("感谢|致谢|道谢|谢谢", "提醒|通知", "邀请|邀约", "祝福|祝贺|贺词", "问候"):
        if re.search(kind, body) and not re.search(kind, original):
            return None
    guide = (
        "为用户写一条可以原样发出的中文短消息。使用第一人称代表发信人。"
        "收信人称呼已经写好，接着写正文。保留要求里具体的事件、物品和时间，不添加没说过的安排。"
        "不要交代你在写消息，不要用署名或占位符。"
    )
    if re.search("感谢|致谢|道谢|谢谢", original):
        guide += "明确说出对方做了什么以及你要感谢的具体事情，不能只说谢谢您的帮助。"
        if not re.search(
            r"周|年|月|日|星期|昨天|今天|明天|前天|上次|当时|最近|刚才|点钟|时候|凌晨|早上|晚上|中午|下午|上午|[0-9]",
            original,
        ):
            guide += "不写时间和日期。用一句话直接感谢对方，不描述经过。"
    elif re.search("提醒|通知对方|让[他她]|请[他她]", original):
        guide += "直接告诉收信人需要记住的事情。时间只能按原文照抄，不自行增加或改变日期。"
    elif re.search("短信|留言|便条|消息", original):
        guide += "告知对方发信人自己将做什么，不要请求对方替你完成。"
    plan = direct("resume", guide, original, limit=92, temperature=0)
    plan.recipient = name
    plan.draft_day = day_only(original)
    return plan


def recall_plan(router, text, facts, manual=False):
    """检索与生成分开。只给生成器用户选中的原话，或本轮检索的事实。"""
    supported = getattr(router, "memory_adapter", None)
    mode = answering_mode(text, facts, manual=manual)
    diet = restriction_mode(facts, mode)
    if not diet and mode != "allergy" and needs_binding(text, facts):
        mode = "memory"
    adapted = bool(supported and mode == "memory")
    engine = "memory" if adapted else "base"
    if adapted and diet == "restriction" and getattr(router, "restriction_adapter", None):
        engine = "restriction"
    if mode in {"memory", "structured"} or manual:
        prompt = memory_messages(facts, text)
        if mode == "allergy":
            prompt[0]["content"] += "只核对明示的过敏原，提醒向商家确认具体成分和交叉接触风险，不能承诺安全。"
    else:
        prompt = recall_messages(facts, text)
    return Plan(
        "recall",
        prompt,
        130,
        0.20,
        tuple(f["turn"] for f in facts),
        use_adapter=adapted,
        recall_engine=engine,
        manual=manual,
    )


def plan_reply(agent, router, text, raw_ap, margin, reason="whole", selected=None):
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
        if reason in {"address", "address_event", "target"}:
            from .addresses import address_clauses

            focus, task = address_clauses(text) or partition(text, router)
        else:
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
    if (
        last == "cancel"
        and len(text) <= 65
        and re.search(r"刚才|先前|之前|这件事|原来|上一|刚刚|那条|那件|那道|那个", text)
        and re.search(r"还(?:要|需|得|会|用)|是否(?:还|已经)|取消了吗|不用.{0,6}(?:对吧|是吗)|已经取消", text)
        and not re.search(r"(?:重新|请|帮我|现在|改成|另一个|新任务|如果|为什么|怎样|怎么)", text)
    ):
        return direct(
            "cancel",
            "先前的任务已由用户明确取消。现在只需简短确认这个状态，不恢复任务，不编造已经完成的工作。",
            text,
            45,
            0,
        )
    if recovering and act in {"ack", "cancel"}:
        if act == "ack" and (waiting(text) or waiting(message_body(text))):
            return direct("ack", "确认可以等一等。简短回应，不催促，也不开始任何工作。", text, 32, 0.2)
        if act == "ack" and (
            _REPAIR_QUESTION.fullmatch(message_body(text))
            or _SOCIAL_CHECK.search(text)
            and re.search(r"[?？]|吗|感受|心情", text)
        ):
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
        if act == "cancel":
            next_task = replacement_request(text)
            if next_task:
                verified = simple_task(next_task) or quantity_answer(next_task)
                if verified:
                    return simple_plan(verified, "cancel")
                return direct("cancel", AFTER + "只回答新提出的要求。", next_task, temperature=0)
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

    if selected:
        return recall_plan(router, text, selected, manual=True)
    if agent.use_memory and recent and not pending and last != "cancel" and act == "new":
        from .evidence_pairs import ownership_update

        if ownership_update(text):
            return direct(
                "normal",
                "对方正在更正刚才说的是谁。用简短的一句话确认听懂了这次更正。"
                "只依据这一条消息，原话里的‘我’指对方。别推测之前的内容，不补充任何建议或问题。",
                text,
                48,
                0,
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
    facts = select_facts(agent.memory.items, text) if agent.use_memory else []
    body = current_request(text) if recovering and act == "request" else text
    if facts and not (pending and SHORT_RESUME.fullmatch(body)):
        from .evidence_pairs import verified_count

        shared = any(f.get("roles") for f in facts)
        count = verified_count(facts, text)
        if count:
            return simple_plan(Exact("从复点原话提取数量", count), "recall", (f["turn"] for f in facts))
        name = None if shared else named_fact(facts, text)
        if name:
            return simple_plan(Exact("从原话提取称呼", name), "recall", (f["turn"] for f in facts))
        choice = None if shared else declared_choice(facts, text)
        if choice:
            return simple_plan(Exact("从原话提取当前选择", choice), "recall", (facts[-1]["turn"],))
        return recall_plan(router, text, facts)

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
        if pending and act == "request":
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
                if len(parts) == 1:
                    pending_message = draft_plan(parts[0], body)
                    if pending_message:
                        return pending_message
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
                    or re.fullmatch(
                        r"(?:现在|好|就|那|请|麻烦|把|将|再|按|照|原来|刚才|上面|前面|之前|先前|上个|的|[，, ]){0,10}"
                        r"(?:那|这|上一|原)(?:句|段|条|个|份|篇)(?:话|内容|原文|句子|文字|稿子|文章|请求|问题)?"
                        r"(?:改|改写|重写|写|翻译|重做|复述|回答|处理|做)(?:一下|完|好|出来|吧|一遍|再|[。！？!?,. ]){0,6}",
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
        plan = direct("resume" if pending and act == "request" else "normal", AFTER, body)
        return plan if pending else add_recent(plan, recent)

    if reason == "reported" or (raw_ap.hostility >= 0.6 and margin is not None):
        if _SOCIAL.search(text) and not _PERSONAL.search(text):
            return add_recent(direct("normal", PERSONA + "\n", text, temperature=0, adapter=True), recent)
        return add_recent(direct("normal", NEUTRAL, text, temperature=0), recent)
    return None
