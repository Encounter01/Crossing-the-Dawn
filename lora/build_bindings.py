"""交换式问答训练。每对样本共用问题与轮次，只有两项资料交换，答案随之改变。"""

import argparse
import hashlib
import json
import random
from pathlib import Path

from dawn.recall_prompt import messages

ROOT = Path(__file__).resolve().parent


def pairs(vocab, rng, j):
    def pick(k):
        return rng.sample(vocab[k], 2)

    a, b = pick("actions")
    u, v = pick("roles")
    m, n = pick("hobbies")
    f, g = pick("food")
    x, y = pick("cities")
    p, q = pick("jobs")
    h, k = pick("collections")
    s, t = pick("toppings")
    drink, _ = pick("drinks")
    p1, p2 = pick("products")
    c1, c2 = pick("colors")
    n1, n2 = pick("names")
    pet, pet2 = pick("animals")
    t1, t2 = pick("time")
    food1, food2 = pick("ingredients")
    uid, tid = rng.sample(range(10, 85), 2)
    c, d = f"U-{uid}A", f"Q-{tid}B"
    order = (f"我得{a}。", f"{u}负责{b}。")
    other = (f"我得{b}。", f"{u}负责{a}。")

    # 所有成对的问题都不携带正确答案标签，不能靠称呼或固定顺序猜测。
    def split(label, left, right, question, answers):
        if j % 2 and len(left) == 2 and label not in {"not_other", "two_names"}:
            left, right = left[::-1], right[::-1]
        if j % 3 != 0:
            left, right = ["".join(left)], ["".join(right)]
        return (label, left, right, question, answers)

    yield split(
        "who",
        order,
        other,
        [f"要{a}的那个人是谁？", f"我们俩中{a}的到底是哪一个？", f"分工里谁该{a}，我还是{u}？"][j % 3],
        [f"你要{a}。", f"{u}负责{a}。"],
    )
    yield split(
        "is_me",
        [f"我自己打算{m}。", f"{u}想去{n}。"],
        [f"我自己打算{n}。", f"{u}想去{m}。"],
        f"想{n}的人是我吗？",
        [f"不是，是{u}。", "是你。"],
    )
    yield split(
        "resolve_name",
        [f"我喜欢{m}。", f"{u}喜欢{n}。"],
        [f"我喜欢{n}。", f"{u}喜欢{m}。"],
        f"我跟{u}，更喜欢{m}的是谁？",
        ["是你。", f"是{u}。"],
    )
    yield split(
        "not_me",
        [f"我爱吃{f}。", f"{u}不吃{f}。"],
        [f"我不吃{f}。", f"{u}爱吃{f}。"],
        f"不吃{f}的人是我还是{u}？",
        [f"是{u}。", "是你。"],
    )
    yield split(
        "not_other",
        [f"{u}最讨厌喝{drink}。", "我正相反，我最爱喝这种饮料。"],
        [f"我最讨厌喝{drink}。", f"{u}正相反，最喜欢喝这种饮料。"],
        f"讨厌{drink}的是我吗？",
        [f"不是，{u}不喜欢，你喜欢。", f"是的，你不喜欢{drink}。"],
    )
    yield split(
        "two_names",
        [f"我将{p1}给了{u}。", f"把{p2}给了{v}。"],
        [f"我将{p1}给了{v}。", f"把{p2}给了{u}。"],
        f"我给{v}的是哪件东西？",
        [p2, p1],
    )
    yield split(
        "people_task",
        [f"{a}的人是{u}。", f"{v}准备{b}。"],
        [f"{a}的人是{v}。", f"{u}准备{b}。"],
        f"谁负责{b}，谁负责{a}？",
        [f"{v}负责{b}，{u}负责{a}。", f"{u}负责{b}，{v}负责{a}。"],
    )
    yield (
        split(
            "whose",
            [f"{u}买了{c1}的{p1}。", f"我买的是{c2}的。"],
            [f"{u}买了{c2}的{p1}。", f"我买的是{c1}的。"],
            f"{c1}的{p1}是谁的？",
            [f"{u}的。", "是你的。"],
        )
        if j % 2 == 0
        else (
            "whose",
            [f"我买了{c2}的{p1}，{u}选的是{c1}的。"],
            [f"我买了{c1}的{p1}，{u}选的是{c2}的。"],
            f"{c1}的{p1}是谁的？",
            [f"是{u}的。", "是你的。"],
        )
    )
    yield split(
        "which_city",
        [f"我想去{y}。", f"{u}准备去{x}。"],
        [f"我想去{x}。", f"{u}准备去{y}。"],
        f"计划去{x}的是谁？",
        [f"{u}。", "你。"],
    )
    yield split(
        "dual_city",
        [f"我给{u}订了去{x}的票。", f"我自己去{y}。"],
        [f"我给{u}订了去{y}的票。", f"我自己去{x}。"],
        "我和对方分别要到哪？",
        [f"你去{y}，{u}去{x}。", f"你去{x}，{u}去{y}。"],
    )
    yield split(
        "two_people",
        [f"我在{x}当{p}。", f"{v}在{y}做{q}。"],
        [f"我在{y}做{q}。", f"{v}在{x}当{p}。"],
        f"你记得我和{v}分别在哪个城市、做什么工作吗？",
        [f"你在{x}当{p}，{v}在{y}做{q}。", f"你在{y}做{q}，{v}在{x}当{p}。"],
    )
    yield split(
        "who_time",
        [f"我每天下午{m}。", f"{u}每天一早就去{n}。"],
        [f"我每天一早就去{n}。", f"{u}每天下午{m}。"],
        "平常我们俩谁早早就出门？",
        [f"{u}会一早出门。", "是你。"],
    )
    yield (
        "pronoun",
        [f"我和{u}这周都要去旅行。", f"我在{x}，对方去{y}。"],
        [f"我和{u}这周都要去旅行。", f"我在{y}，对方去{x}。"],
        "这周我们各去什么地方？",
        [f"你去{x}，{u}去{y}。", f"你去{y}，{u}去{x}。"],
    )
    yield (
        "own_animals",
        [f"{u}的{pet}叫{n1}，我养的那只叫{n2}。"],
        [f"{u}的{pet}叫{n2}，我养的那只叫{n1}。"],
        f"我自己家的{pet}叫啥名字？只说名字。",
        [n2, n1],
    )
    yield (
        "both_animals",
        [f"我家{pet}叫{n1}，{u}家有个{pet2}叫{n2}。"],
        [f"我家{pet}叫{n2}，{u}家有个{pet2}叫{n1}。"],
        "帮我分别确认我和对方的宠物名。",
        [f"你的{pet}叫{n1}，{u}的{pet2}叫{n2}。", f"你的{pet}叫{n2}，{u}的{pet2}叫{n1}。"],
    )
    yield (
        "tickets",
        [f"我的牌号是{c}，{u}拿的是{d}。"],
        [f"我的牌号是{d}，{u}拿的是{c}。"],
        "哪一个编号是我个人的？只写编号。",
        [c, d],
    )
    yield (
        "assign",
        [f"{u}点了{g}，我自己想吃{f}。"],
        [f"{u}点了{f}，我自己想吃{g}。"],
        "我点的是哪道菜来着？",
        [f, g],
    )
    yield split(
        "both_like",
        [f"{u}喜欢{n}。", f"我通常会{m}。"],
        [f"{u}喜欢{m}。", f"我通常会{n}。"],
        f"{u}喜欢干什么？我呢？",
        [f"{u}喜欢{n}，你通常会{m}。", f"{u}喜欢{m}，你通常会{n}。"],
    )
    yield (
        "corrected_subject",
        [f"我不吃{food1}。", f"上面那条说的是{u}。我自己的忌口是{food2}。"],
        [f"我不吃{food2}。", f"之前说的是{u}。我个人不吃{food1}。"],
        "那么我自己的忌口到底是哪样？",
        [f"你不吃{food2}。", f"你不吃{food1}。"],
    )
    yield (
        "who_knows",
        [f"{u}会{a}，我会{b}。"],
        [f"{u}会{b}，我会{a}。"],
        f"会{a}的是我吗？",
        [f"不是，是{u}。", "是你。"],
    )
    yield (
        "scheduled",
        [f"我们原定{t1}去上课。", f"计划有变，最后改到{t2}。"],
        [f"我们原定{t2}去上课。", f"计划有变，最后改到{t1}。"],
        "课改到什么时候了？",
        [t2, t1],
    )
    yield (
        "hobby",
        [f"起先我特别喜欢{m}。", f"到了今年，慢慢改成{n}。"],
        [f"起先我特别喜欢{n}。", f"到了今年，慢慢改成{m}。"],
        "先后爱好有什么变化？",
        [f"你起先喜欢{m}，今年改成{n}。", f"你起先喜欢{n}，今年改成{m}。"],
    )
    yield (
        "collected",
        [f"以前我一直在收集{h}。", f"这一两年转为收集{k}了。"],
        [f"以前我一直在收集{k}。", f"这一两年转为收集{h}了。"],
        "我现在收藏什么，原来又是什么？",
        [f"你现在收集{k}，以前收集{h}。", f"你现在收集{h}，以前收集{k}。"],
    )
    yield (
        "career",
        [f"我在{x}做过{p}。", f"后来到了{y}，现在是{q}。"],
        [f"我在{y}做过{q}。", f"后来到了{x}，现在是{p}。"],
        "我之前和现在干的活以及地点，能说一下吗？",
        [f"你之前在{x}做{p}，现在在{y}做{q}。", f"你之前在{y}做{q}，现在在{x}做{p}。"],
    )
    yield (
        "profession",
        [f"我以前在{x}开{p1}店。", f"现在转行，在{y}当{p}。"],
        [f"我以前在{y}开{p2}店。", f"现在转行，在{x}当{q}。"],
        "换行当之前我在哪做什么？现在做哪一行？",
        [f"你以前在{x}开{p1}店，现在在{y}当{p}。", f"你以前在{y}开{p2}店，现在在{x}当{q}。"],
    )
    yield (
        "past_first",
        [f"我是{p}，以前做过{q}。"],
        [f"我是{q}，以前做过{p}。"],
        "我当前的岗位是什么？",
        [f"你是{p}。", f"你是{q}。"],
    )
    yield (
        "present_first",
        [f"我眼下在{y}工作。", f"想起去年我还在{x}上班。"],
        [f"我眼下在{x}工作。", f"想起去年我还在{y}上班。"],
        "我最近上班的城市是？",
        [y, x],
    )
    yield (
        "move",
        [f"现在我住在{x}。", f"下个月打算搬往{y}。"],
        [f"现在我住在{y}。", f"下个月打算搬往{x}。"],
        "我目前住哪，接下来想搬去哪里？",
        [f"你住在{x}，打算搬去{y}。", f"你住在{y}，打算搬去{x}。"],
    )
    yield (
        "how",
        [f"我现在都是{t1}{m}。", f"前年有空时我喜欢{t2}{n}。"],
        [f"我现在都是{t2}{n}。", f"前年有空时我喜欢{t1}{m}。"],
        "我现在一般何时做什么？",
        [f"你现在一般{t1}{m}。", f"你现在一般{t2}{n}。"],
    )
    yield (
        "update",
        [f"我想去{y}。", f"不对，最终还是决定改去{x}。"],
        [f"我想去{x}。", f"不对，最终还是决定改去{y}。"],
        "最后定下的目的地？",
        [x, y],
    )
    yield (
        "two_fields",
        [f"我平日是{p}。", f"每到{t2}我习惯{m}。"],
        [f"我平日是{q}。", f"每到{t1}我习惯{n}。"],
        "还记得我的职业和业余安排吗？",
        [f"你是{p}，每到{t2}会{m}。", f"你是{q}，每到{t1}会{n}。"],
    )
    yield (
        "name",
        [f"我叫{n1}，熟人可以喊我{n2}。"],
        [f"我叫{n2}，熟人可以喊我{n1}。"],
        "如果咱们是熟人怎么称呼我？",
        [f"我会喊你{n2}。", f"我会喊你{n1}。"],
    )
    yield (
        "address",
        [f"人多时喊我{n1}。私底下喊我{n2}。"],
        [f"人多时喊我{n2}。私底下喊我{n1}。"],
        "私下你准备怎么称呼我来着？",
        [f"我会叫你{n2}。", f"我会叫你{n1}。"],
    )
    yield (
        "alters",
        [f"我买{drink}向来不加{s}。", f"但{u}喜欢多加{s}。"],
        [f"我买{drink}向来多加{s}。", f"但{u}不加{s}。"],
        "我自己去买的话要给店员说什么？",
        [f"一杯{drink}，不要加{s}。", f"一杯{drink}，请多加{s}。"],
    )
    yield (
        "order",
        [f"{drink}我要温的，不加{s}，多放{t}。"],
        [f"{drink}我要温的，不加{t}，多放{s}。"],
        "请帮我组织一句点饮料的话。",
        [f"请给我一杯温的{drink}，不要加{s}，多放{t}。", f"请给我一杯温的{drink}，不要加{t}，多放{s}。"],
    )
    yield (
        "not_less",
        [f"我喝{drink}时只要无糖，不要少糖。"],
        [f"我喝{drink}时只要少糖，不是无糖。"],
        "现在给我选的甜度是什么？",
        ["无糖。", "少糖。"],
    )
    yield (
        "restriction",
        [f"我只接受去冰，不能是少冰。{u}喜欢多冰。"],
        [f"少冰就行，不能完全没冰。{u}喜欢多冰。"],
        "按我本人的要求选什么冰量？",
        ["去冰。", "少冰。"],
    )
    yield (
        "menu",
        [f"我想要{f}，不要放{food2}，多放{food1}。"],
        [f"我想要{f}，不要放{food1}，多放{food2}。"],
        "能不能把我要说的点单话写出来？",
        [f"麻烦给我一份{f}，不放{food2}，多放{food1}。", f"麻烦给我一份{f}，不放{food1}，多放{food2}。"],
    )
    yield (
        "avoid",
        [f"我不碰{food1}，{v}不吃{food2}。"],
        [f"我不碰{food2}，{v}不吃{food1}。"],
        "我自己点餐应当避开哪种配料？",
        [f"你要避开{food1}。", f"你要避开{food2}。"],
    )
    yield (
        "clarify",
        [f"{u}对{food2}过敏，我对{food1}过敏。"],
        [f"{u}对{food1}过敏，我对{food2}过敏。"],
        "我本人对哪一样过敏？",
        [f"你对{food1}过敏。", f"你对{food2}过敏。"],
    )
    yield (
        "missing",
        [f"我养的{pet}叫{n2}。"],
        [f"我养的{pet2}叫{n1}。"],
        "我养的宠物名和具体年龄是什么？",
        [f"你养的{pet}叫{n2}，年龄没有提到。", f"你的{pet2}叫{n1}。你还没说过它多大。"],
    )
    yield (
        "partial",
        [f"我今年去了{x}。", f"平时喜欢{m}。"],
        [f"我今年去了{y}。", f"平时喜欢{n}。"],
        "我喜欢干嘛，我的生日又是哪天？",
        [f"你喜欢{m}，还没提过生日。", f"你喜欢{n}。你的生日我不知道。"],
    )


def build(seed=731):
    lex = json.loads((ROOT / "memory_lexicon.json").read_text(encoding="utf8"))
    rng = random.Random(seed)
    training = []
    seen = set()
    for j in range(18):
        for label, a, b, q, answers in pairs(lex, rng, j):
            if a == b or len(a) != len(b) or answers[0] == answers[1]:
                raise ValueError("未形成可区分的对照")
            if j % 3 == 1:
                filler = rng.choice(lex["distractor"])
                a, b = [*a, filler], [*b, filler]
            nums = sorted(rng.sample(range(1, 30), len(a)))
            pair = []
            for facts, reply in zip((a, b), answers, strict=True):
                rows = [dict(turn=n, text=text) for n, text in zip(nums, facts, strict=True)]
                payload = messages(rows, q)
                if payload[-1]["content"] in seen:
                    raise ValueError("相同的问答文本重复出现")
                seen.add(payload[-1]["content"])
                pair.append(
                    dict(messages=payload, reply=reply, request_family=f"binding_{j:02}", source=label)
                )
            rng.shuffle(pair)
            training.extend(pair)
    return training


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, default=ROOT / "train_bindings.jsonl")
    args = ap.parse_args()
    examples = build()
    content = "".join(
        json.dumps(r, ensure_ascii=False, separators=(",", ":")) + "\n" for r in examples
    ).encode("utf8")
    if args.out.exists() and args.out.read_bytes().replace(b"\r\n", b"\n") != content:
        ap.error("保留旧记录，请换一个文件名")
    if not args.out.exists():
        args.out.write_bytes(content)
    print(len(examples), hashlib.sha256(content).hexdigest())


if __name__ == "__main__":
    main()
