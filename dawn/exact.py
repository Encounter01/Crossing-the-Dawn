"""无歧义的单步数值与文本操作。只在完整请求匹配时提供结果，其他情形返回 None。"""

import re
import unicodedata
from dataclasses import dataclass
from fractions import Fraction


@dataclass(frozen=True)
class Exact:
    kind: str
    value: str


_DIGITS = dict(zip("零一二三四五六七八九", range(10)))
_DIGITS.update({"两": 2, "〇": 0})
_CN = "零〇一二两三四五六七八九"
_INTEGER = rf"(?:\d{{1,10}}|[{_CN}十百千]{{1,10}})"
_NUMBER = rf"(?:负|-)?(?:\d{{1,10}}(?:\.\d{{1,6}})?|[{_CN}十百千]{{1,10}}(?:点[{_CN}]{{1,6}})?)"
_OP = r"加上?|减去?|乘以?|除以|[+\-×÷*/]"
_QUOTE = r"(?:“([^”\n]{1,100})”|‘([^’\n]{1,100})’|「([^」\n]{1,100})」|『([^』\n]{1,100})』|\x22([^\x22\n]{1,100})\x22)"
_PREFIX = re.compile(
    r"^(?:(?:好[的吧]?|那|请问|请你|请|你|麻烦你|麻烦|帮我|替我|给我(?=算|计算|核算)|能否|能不能|现在|再|直接|"
    r"写出|告诉我|给出|只给出|只回答|只写出|回答|问下|问一下|先|核对一下|算一算|计算一下|算一下|"
    r"计算|算算|算|确认一下|重新算|写一下|数一下|数一数|数数|统计一下|核算一下)[ ,，:：、]*){0,7}"
)
_SUFFIX = re.compile(
    r"[,。?!; ]*(?:(?:只|就|仅)(?:要|留|回答|给|写|输出|说|用)(?:下|出|我|最后的|一个|三个|两个|四个|五个|完整|阿拉伯|大写|小写|改好的|这个|这|原样)*"
    r"(?:数字和冒号|数字|答案|结果|数列|字符|字母|一个字|字|数|词|时间|符号|短句|句子)(?:即可|就行|就好)?"
    r"|给(?:一个)?数字|(?:用|写)(?:阿拉伯)?数字(?:作答|回答)?|(?:不用|不必|别|不|不要)(?:再|附加|加)?解释)[ ,。?!;]*$"
)
_ARITH = re.compile(
    rf"({_NUMBER})({_OP})({_NUMBER})(?:的(和|差|积|商|结果))?(?:是多少|是几|等于几|等于多少|等于|=)?"
)
_TIME = re.compile(
    rf"(凌晨|清晨|早上|上午|中午|下午|傍晚|晚上|夜里)([{_CN}十0-9]{{1,4}})点"
    rf"(?:(半|一刻|三刻)|([{_CN}十0-9]{{1,4}})分?)?"
)
_SIMPLE_LIST = re.compile(rf"-?{_INTEGER}(?:[、,和与]-?{_INTEGER}){{1,19}}")
_HAN = re.compile(r"[\u3400-\u9fff]+")


def _int(s):
    if s.isascii() and s.isdigit():
        return int(s)
    if not s:
        raise ValueError
    if all(c in _DIGITS for c in s):
        if len(s) > 1 and _DIGITS[s[0]] != 0:
            raise ValueError
        return int("".join(str(_DIGITS[c]) for c in s))
    total, val, prev = 0, None, 10000
    for c in s:
        if c in _DIGITS:
            if val not in (None, 0):
                raise ValueError
            val = _DIGITS[c]
        else:
            scale = {"十": 10, "百": 100, "千": 1000}.get(c)
            if not scale or scale >= prev:
                raise ValueError
            if not total and val is None and scale == 10:
                val = 1
            if not val:
                raise ValueError
            total += val * scale
            prev, val = scale, None
    if val is not None and prev > 10 and not any(s.endswith(z + s[-1]) for z in "〇零"):
        raise ValueError  # “一百二”等口语省略有歧义。
    return total + (val or 0)


def _fraction(s):
    if s.startswith(("负", "-")):
        return -_fraction(s[1:])
    if s.isascii():
        return Fraction(s)
    left, _, tail = s.partition("点")
    if not tail:
        return Fraction(_int(left))
    digits = "".join(str(_DIGITS[c]) for c in tail)
    return Fraction(_int(left)) + Fraction(int(digits), 10 ** len(tail))


def _render(f):
    if f.denominator == 1:
        return str(f.numerator)
    # 不用浮点近似。没有短的有限小数时交回模型。
    d = f.denominator
    for k in range(1, 11):
        if 10**k % d == 0:
            a = str(abs(f.numerator) * 10**k // d).zfill(k + 1)
            return ("-" if f < 0 else "") + a[:-k] + "." + a[-k:]
    return None


def _literal_task(s):
    parts = list(re.finditer(_QUOTE, s))
    if not parts or len(parts) > 3:
        return
    literals = [next(value for value in p.groups() if value is not None) for p in parts]
    # 仅将引号以外的文字作格式归一。要求保留引文中的空格、数字和标点。
    form = re.sub(_QUOTE, "□", s)
    form = re.sub(r"\s+", "", form).replace("，", ",")
    val = literals[0]
    if len(literals) == 1:
        if _HAN.fullmatch(val) and re.fullmatch(
            r"(?:把|数一数|数数|统计)?□(?:中|里|有|中有|里有|共有|一共|一共有|里一共有|里面一共有|里面有|一共是|的|里的|中的)?(?:多少|几)?(?:个)?(?:汉字|字)(?:数出来|的个数|数|数量|有几个)?",
            form,
        ):
            if re.search(r"多少|几个|数出来|数一数|数数|统计|字数|数量|个数", form):
                return Exact("汉字计数", str(len(val)))
        if re.fullmatch(
            r"(?:取|提取|找出|给出|只给|把)?□(?:这个词组|这个词|这句话|这串号码)?(?:中|里|的|中的|里的)?(?:首|第一个|第1个|末尾那个|末尾的|末|最后一个)(?:字|汉字|字符|字母)(?:取出来|摘出来|提取出来|是什么|是哪个|是啥)?",
            form,
        ):
            if val.isascii() or _HAN.fullmatch(val):
                return Exact("首尾字符", val[0] if re.search(r"首|第一个|第1个", form) else val[-1])
        repeat = re.fullmatch(
            rf"(?:把|将)?□(?:连续|重复|连着)?(?:写|输出|重复)({_INTEGER})(?:遍|次)(?:,?中间不(?:要|加|留)?空格)?",
            form,
        )
        if not repeat:
            repeat = re.fullmatch(
                rf"(?:连续|连着)?(?:写|输出|重复)({_INTEGER})个(?:连续|连在一起|相连|连着|没有间隔)(?:的)?□(?:字|字符|字母)?",
                form,
            )
        if repeat:
            times = _int(repeat[1])
            if 1 <= times <= 30 and times * len(val) <= 150:
                return Exact("连续书写", val * times)
        if re.fullmatch(
            r"(?:把|将|给)?□(?:末尾|句末|后面|结尾)?(?:补上|加上|加|补一?个|加一?个)(?:中文)?(?:感叹号|句号|问号|逗号)(?:,?写完整(?:短句|句子))?",
            form,
        ):
            mark = next(
                p for k, p in (("句号", "。"), ("感叹号", "！"), ("问号", "？"), ("逗号", "，")) if k in form
            )
            return Exact("补标点", val + mark)
    if len(literals) == 2 and re.fullmatch(
        r"(?:把|将)?□(?:和|与|、)□(?:拼接起来|拼起来|拼成一个词|连成一个词|连起来|拼接)", form
    ):
        return Exact("拼接", "".join(literals))
    if len(literals) == 2 and re.fullmatch(r"(?:把|将)?□(?:替换成|替换为|换为|换成|改成|改为)□", form):
        return Exact("替换", literals[1])
    if len(literals) == 3 and re.fullmatch(
        r"(?:把|将)?(?:短语|句子)?□(?:中|里|里面)?(?:的)?□(?:换成|替换成|替换为|改成|改为|换为)□", form
    ):
        before, after = literals[1:]
        if val.count(before) == 1:
            return Exact("替换", val.replace(before, after))


def _time_task(s):
    if not re.fullmatch(
        r"(?:用|把|将|按)?(?:24|二十四)小时制(?:写出|表示|写|输出).+|(?:把|将)?.+(?:改成|换成|写成|用|转换成|转为|按|转成|变成|转换为)(?:24|二十四)小时制(?:表示|输出|写出)?",
        s,
    ):
        return
    match = _TIME.search(s)
    if match is None:
        return
    if re.search(
        r"[^把将请用按改成写出转换为变时小制表示输出,二十四24]", s[: match.start()] + s[match.end() :]
    ):
        return
    period, hour, fraction, minute = match.groups()
    h = _int(hour)
    m = _int(minute) if minute else {None: 0, "半": 30, "一刻": 15, "三刻": 45}[fraction]
    if h > 12 or m >= 60 or h < 1:
        return
    if period in ("下午", "傍晚", "晚上", "夜里") and h != 12:
        h += 12
    if period in ("凌晨", "晚上", "夜里") and h == 12:
        h = 0
    if period == "中午" and 1 <= h <= 2:
        h += 12
    return Exact("时间换算", f"{h:02d}:{m:02d}")


def exact_answer(text):
    """代码不执行输入。固定大小的完整语法，无法识别或有歧义时回退。"""
    if not isinstance(text, str) or len(text) > 200 or not text.strip():
        return None
    if re.search(
        r"为什么|解释(?:原因|理由|思路)|同时|还要|然后|顺便|接下来|修改为大写金额|保留小数|上一步", text
    ):
        return None
    s = text.strip().strip(" 。?!！？")
    s = _PREFIX.sub("", s, count=1)
    s = _SUFFIX.sub("", s).strip(" 。?!！？,，")
    s = re.sub(r"[,，。]?\s*(?:请)?(?:只写|只输出|只给)(?:修改后|改好|调整后)的(?:话|句子|短句|结果)$", "", s)
    try:
        val = _literal_task(s)
        if val:
            return val
        s = unicodedata.normalize("NFKC", s)
        if re.search(r"\d\s+\d", s):
            return None
        s = re.sub(r"\s+", "", s)
        s = _SUFFIX.sub("", s).strip(" 。?!,")
        if s.startswith("把") or s.startswith("将"):
            if _ARITH.fullmatch(s[1:]) or re.fullmatch(rf"{_NUMBER}的?一半", s[1:]):
                s = s[1:]
        m = _ARITH.fullmatch(s)
        if m:
            if re.fullmatch(r"0\d+[-/]\d+|\d+[-/]0\d+", s):
                return None
            x, op, y = _fraction(m[1]), m[2], _fraction(m[3])
            if (
                m[4] in ("和", "差", "积", "商")
                and op[0] not in {"和": "+加", "差": "-减", "积": "*×乘", "商": "÷/除"}[m[4]]
            ):
                return None
            if op[0] in "+加":
                v = x + y
            elif op[0] in "-减":
                v = x - y
            elif op[0] in "*×乘":
                v = x * y
            else:
                v = x / y
            answer = _render(v)
            return Exact("四则运算", answer) if answer is not None else None
        m = re.fullmatch(rf"({_NUMBER})的?一半(?:是多少|是几|是多少呢)?", s)
        if m:
            return Exact("减半", _render(_fraction(m[1]) / 2))
        m = re.fullmatch(
            r"(?:把|将)?(\d{2,30})(?:的数字)?(?:倒过来写|倒着写|逆序输出|反过来写)(?:,?保留([一二三四五六七八九十\d]+)位)?",
            s,
        )
        if m and (not m[2] or _int(m[2]) == len(m[1])):
            return Exact("倒序", m[1][::-1])
        m = re.fullmatch(
            r"(?:把|将)?(?:(?:大写|小写|英语|英文)?(?:字母|单词))?([a-zA-Z]{1,48})(?:的|全部)?"
            r"(?:改成|转成|转换成|换成|变成|改为|转换为)?(大写|小写)(?:形式|字母)?"
            r"(?:,?(?:输出这[一二三四五六七八九十]个字母即可|只(?:写|说|给|输出|回答)(?:这个|该)?单词))?",
            s,
        )
        if m:
            return Exact("大小写", m[1].upper() if m[2] == "大写" else m[1].lower())
        nums = _SIMPLE_LIST.search(s)
        if nums:
            values = [int(n) if n.startswith("-") else _int(n) for n in re.split(r"[、,和与]", nums[0])]
            pattern = s[: nums.start()] + "□" + s[nums.end() :]
            if re.fullmatch(
                r"(?:把|将)?□(?:按|按照)?(?:升序|降序|从小到大|从大到小)(?:排好|排列|排序|排一下|列出|列出来)?",
                pattern,
            ):
                return Exact(
                    "数列排序", ", ".join(map(str, sorted(values, reverse=("降序" in s or "从大到小" in s))))
                )
            if re.fullmatch(
                r"(?:在|从)?□,?(?:中|里|里面)?(?:谁是|哪一个是|哪个是|选出|找出)?(?:唯一的)?[奇偶]数(?:是哪个|是哪一个)?",
                pattern,
            ):
                hits = [n for n in values if n % 2 == int("奇" in s)]
                if len(hits) == 1:
                    return Exact("奇偶筛选", str(hits[0]))
        return _time_task(s)
    except (ValueError, ZeroDivisionError):
        return None
