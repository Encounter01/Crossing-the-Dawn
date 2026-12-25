"""有限的数量核对。只处理一组明确包装数量和单个折扣，不求解任意应用题。"""

import re
import unicodedata
from dataclasses import dataclass
from fractions import Fraction

from .exact import _INTEGER, _NUMBER, Exact, _fraction, _int, _render

_PACK = r"(?:盒|箱|包|袋|捆|套|卷|排|板|篮|筐|桶|组|本|班|层)"
_UNIT = r"(?:份|件|支|本|张|块|罐|盒|根|只|个|袋|瓶|颗|枚|人|页|米|条|双|朵|套|粒)"
_GROUP = re.compile(rf"(?<![\d.负\-])({_INTEGER})({_PACK})(?![半多余到至])")
_SINGLE = re.compile(
    rf"每({_PACK})(?:中|里)?(?:是|装|装有|放|含|有|共|只有|各有|各装|共有)?"
    rf"({_INTEGER})({_UNIT})"
)
_UPDATE = re.compile(
    r"更正|变更|换成|改成|说错|应当是|应该是|其实是|改一下|实际|改为|现在是|只有|重新算|其他不变"
)
_SKIP = re.compile(
    r"大约|差不多|可能|大概|剩下|剩余|额外|再加|又加|增加|减去|多出|除去|送出|取出|拿走|少了|"
    r"退回|扣除|满减|运费|四舍五入|解释|讲解|为什么|剩几|多余|坏了|一半|每次|赠送|有的|"
    r"分别|分别是|拆分|折上折|优惠券|多个|多盒|多箱|不用算|别算|不必|不要算|以前的|先前的结果"
)
_TOTAL = re.compile(
    r"一共|合计|总共|总[数量额计]|共(?:有|计|几|多少)|一共有|最后.{0,4}(?:结果|答案)|"
    r"最终.{0,4}(?:结果|答案)|再算|重算|重新算|核对|算错|不对|确定吗|合起来"
)
_PRICE = re.compile(rf"(?:原价|售价|标价|价格)(?:是|为|为人民币)?({_NUMBER})(?:元|块钱|块)")
_DISCOUNT = re.compile(
    r"打?([零〇一二两三四五六七八九十0-9]{1,2}(?:[点.][零〇一二两三四五六七八九十0-9])?)折"
)


def _compact(s):
    return re.sub(r"\s+", "", unicodedata.normalize("NFKC", s))


@dataclass(frozen=True)
class Pack:
    count: int
    group: str
    each: int
    unit: str


def _pack(text, *, statement=False):
    s = _compact(text)
    if _SKIP.search(s) or not (statement or _TOTAL.search(s)):
        return None
    groups = list(_GROUP.finditer(s))
    single = list(_SINGLE.finditer(s))
    if len(single) != 1:
        return None
    one = single[0]
    groups = [g for g in groups if g[1] and g[2] == one[1] and g.end() <= one.start()]
    if len(groups) != 1:
        return None
    g = groups[0]
    rest = s[: g.start()] + s[g.end() : one.start()] + s[one.end() :]
    if re.search(
        r"\d|[一二两三四五六七八九十百千](?:元|件|支|本|张|块|盒|根|个|袋|瓶|颗|人|米|箱|包|份|篮|筐|桶|组|层|罐|只|卷|排|套|班)|"
        r"重量|多少钱|平均|各有多少|每.{1,6}(?:多少|几)|[+×*/÷=]|减去|两倍|一半|两组|单价|金额|元|售价|价格",
        rest,
    ):
        return None
    if re.search(r"(?:一共|合计|共有|总共|共)[有几多少]*" + _UNIT, rest) and one[3] not in rest:
        return None
    a, b = _int(g[1]), _int(one[2])
    if not 0 < a <= 100000 or not 0 < b <= 100000 or g[2] == one[3]:
        return None
    return Pack(a, g[2], b, one[3])


def _sale(text):
    s = _compact(text)
    if _SKIP.search(s) or re.search(
        r"省|少花|减免|便宜|优惠多少|几折|差价|原价是多少|折扣率|花掉|减了|返现|二次|再打|税|成本|利润|百分",
        s,
    ):
        return None
    prices = list(_PRICE.finditer(s))
    factors = list(_DISCOUNT.finditer(s))
    if (
        len(prices) != 1
        or len(factors) != 1
        or not re.search(r"多少|折后|到手|实付|现价|卖价|付几|付款|最后|结果|计算", s)
    ):
        return None
    if len(re.findall(_NUMBER, re.sub(r"^一(?:个|件|条|台|双|只)", "", s))) != 2:
        return None
    price = _fraction(prices[0][1])
    raw = factors[0][1]
    if len(raw) == 2 and raw not in ("十", "10") and "." not in raw and "点" not in raw:
        rate = Fraction(_int(raw[0]) * 10 + _int(raw[1]), 100)
    else:
        rate = _fraction(raw) / 10
    if 0 < rate <= 1 and price >= 0:
        value = _render(price * rate)
        if value is not None:
            return Exact("折后价格", value)
    return None


def quantity_answer(text, recent=()):
    """新的明确条件优先。用户换题、存在多组条件、单位不一致时不直接给结果。"""
    if len(text) > 180 or _SKIP.search(text):
        return None
    s = _compact(text)
    try:
        sale = _sale(s)
        if sale:
            return sale
        pack = _pack(s)
        if pack:
            return Exact("数量合计", str(pack.count * pack.each))
        if not recent or not (_UPDATE.search(s) or _TOTAL.search(s) or "每" in s):
            return None
        prev = None
        for r in recent:
            if r.get("interaction") in {"pause", "ack", "cancel"}:
                prev = None
                continue
            q = r["user"]
            candidate = _pack(q, statement=True)
            if candidate:
                prev = candidate
            elif prev and _UPDATE.search(q):
                prev = _change(prev, _compact(q))
            elif prev and not (
                r.get("operation") in {"数量合计", "每份数量", "份数"} or _TOTAL.search(q) and len(q) <= 36
            ):
                prev = None
        if not prev:
            return None
        if _UPDATE.search(s):
            prev = _change(prev, s)
            if not prev:
                return None
        elif not _CHALLENGED.search(s) and re.search(_INTEGER, s.replace("一下", "").replace("一共", "总共")):
            return None
        if re.search(rf"每{prev.group}.{{0,8}}(?:几|多少|数量)", s):
            return Exact("每份数量", str(prev.each))
        if re.search(rf"(?:几|多少){prev.group}", s):
            return Exact("份数", str(prev.count))
        if (
            len(s) < 60
            and _TOTAL.search(s)
            and not re.search(r"另|别的|换个|时间|价格|百分比|平均|日期|费用", s)
        ):
            if re.search(r"每|(?:多少|几)" + _UNIT, s) and not (_UPDATE.search(s) or prev.unit in s):
                return None
            return Exact("数量合计", str(prev.count * prev.each))
    except (ValueError, ZeroDivisionError):
        return None


_CHALLENGED = re.compile(r"不对|算错|明明|核对|确定吗|是不是|应该是")


def _change(prev, s):
    if len(re.findall(_INTEGER, s.replace("一下", "").replace("一共", "总共"))) != 1 or _SKIP.search(s):
        return None
    single = _SINGLE.search(s)
    if single and single[1] == prev.group and single[3] == prev.unit:
        value = _int(single[2])
        if 0 < value <= 100000:
            return Pack(prev.count, prev.group, value, prev.unit)
    group = _GROUP.search(s)
    if group and group[2] == prev.group and "每" not in s:
        value = _int(group[1])
        if 0 < value <= 100000:
            return Pack(value, prev.group, prev.each, prev.unit)
    return None
