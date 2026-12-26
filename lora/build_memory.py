"""成组构造用户资料问答。交换人物、时间或否定对象，不读取测评文件和用户存档。"""

import argparse
import hashlib
import json
import random
from pathlib import Path

from dawn.recall_prompt import messages

HERE = Path(__file__).resolve().parent
SOURCE = HERE / "memory_lexicon.json"
PAIR_COUNT = 12


def tasks(index, pairs):
    """每个小组内有两条原始提问和两条交换事实的对照。用户输入和答案均显式构造。"""
    (
        (who, other),
        (a, b),
        (city, town),
        (job, work),
        (item, object2),
        (x, y),
        (c, d),
        (food, dish),
        (spice, addon),
        (topping, extra),
        (pet, animal),
        (nick, label),
        (drink, cup),
        (task, other_task),
        (clock, when),
        (unknown, unknown2),
    ) = pairs
    j = index % 3
    # 两种用户提问会交替出现，不能只学会选最后一个名字或名词。
    yield (
        "roles",
        [
            f"我{who}一直喜欢{b}，我自己喜欢{a}。"
            if who in ("弟弟", "妈妈", "哥哥", "爸爸", "姐姐")
            else f"{who}最喜欢{b}，我更喜欢{a}。"
        ],
        [
            ("你记得我最喜欢做什么事吗？", f"你喜欢{a}。"),
            (f"我和{who}分别喜欢什么？", f"你喜欢{a}，{who}喜欢{b}。"),
        ],
    )
    yield (
        "who",
        [f"我平常会{a}。", f"{who}这阵子常{b}。"],
        [(f"谁会{a}，是我还是{who}？", f"是你，{who}常{b}。"), (f"我们两人里面，{b}的是谁？", f"是{who}。")],
    )
    yield (
        "negative",
        [f"{who}不爱{a}。", f"我和{who}不一样，我最爱{a}。"],
        [
            (f"不爱{a}的人是我吗？", f"不是，不爱{a}的是{who}。你最爱{a}。"),
            (f"喜欢{a}的那个人是谁来着？", "是你。"),
        ],
    )
    yield (
        "distinct",
        [f"我不{b}，我喜欢{a}。", f"{who}平日倒是很喜欢{b}。"],
        [(f"{b}的是我还是{who}？", f"是{who}。"), (f"我跟{who}两个人里面，有谁不{b}？", f"你不{b}。")],
    )
    yield (
        "assignment",
        [f"这周我负责{task}，{who}负责{other_task}。"],
        [
            (f"这周要{other_task}的是谁？", f"{who}负责{other_task}。"),
            ("我俩的分工还记得吗？", f"你负责{task}，{who}负责{other_task}。"),
        ],
    )
    yield (
        "other_pair",
        [f"{other}需要{other_task}，{who}要{task}。", "我的任务是到场帮忙。"],
        [
            (f"{who}和{other}的任务分别是什么？", f"{who}要{task}，{other}要{other_task}。"),
            (f"{task}是谁的任务？", f"是{who}的。"),
        ],
    )
    yield (
        "do_not_switch",
        [f"{who}最近负责{task}。", f"轮到我了，我得去{other_task}。"],
        [
            ("我该去做的事是哪件？", f"你该去{other_task}。"),
            (f"我和{who}谁需要{task}呢？", f"{who}需要{task}。"),
        ],
    )
    yield (
        "relative_time",
        [f"每到{clock}，我都会{a}。", f"{who}则在{when}{b}。"],
        [
            ("我通常在什么时间做什么？", f"你通常在{clock}{a}。"),
            (f"我和{who}的安排有什么不同？", f"你在{clock}{a}，{who}在{when}{b}。"),
        ],
    )
    yield (
        "colour",
        [f"{who}买的{item}是{y}的，我买的是{x}的。"],
        [(f"我买的{item}是什么颜色的？", f"是{x}的。"), (f"我和{who}谁的{item}是{y}的？", f"{who}的。")],
    )
    yield (
        "brand",
        [
            f"我家{item}的牌子是{nick}。"
            if item in ("电子秤", "收音机", "台式电扇")
            else f"我的{item}是{nick}牌的。",
            f"换了个{object2}，这次选了{label}牌。",
        ],
        [
            (f"我的{item}是什么牌子？", f"{nick}牌。"),
            (f"{object2}和{item}分别是哪个牌子的？", f"{object2}是{label}牌，{item}是{nick}牌。"),
        ],
    )
    yield (
        "travel",
        [f"我向{who}推荐去{town}，我自己要去{city}。", f"{who}同意了，票也订好了。"],
        [
            ("我们各自要去的城市是哪儿？", f"你去{city}，{who}去{town}。"),
            (f"我给{who}建议去哪个城市？", f"你建议{who}去{town}。"),
        ],
    )
    yield (
        "people_places",
        [f"我刚从{city}出差回来。", f"{who}去的是{town}。"],
        [
            (f"我和{who}各去了哪座城市？", f"你去了{city}，{who}去了{town}。"),
            (f"去过{city}的是哪一个人？", "是你。"),
        ],
    )
    yield (
        "career",
        [f"我先前在{city}做{job}。", f"后来换了工作，现在在{town}当{work}。"],
        [
            ("旧工作和现在的工作分别在哪，职位是什么？", f"以前你在{city}做{job}，现在在{town}当{work}。"),
            (
                ("我当前做什么工作？", f"你在{town}当{work}。")
                if j
                else ("我转行前的工作是什么？", f"你之前在{city}做{job}。")
            ),
        ],
    )
    yield (
        "calendar",
        [f"我现在住在{city}。", f"搬家前，我一直住在{town}。"],
        [
            ("我如今常住的地方叫啥？", f"你现在住在{city}。"),
            ("能说说我原先住哪儿，又搬到了哪儿吗？", f"你原来住在{town}，现在住在{city}。"),
        ],
    )
    yield (
        "two_fields",
        [f"我白天是{job}。", f"每到{clock}，我会{a}。"],
        [
            (f"我平时是什么职业，{clock}会干嘛？", f"你是{job}，{clock}会{a}。"),
            ("还记得我的爱好和职业吗？", f"你喜欢{a}，工作是{job}。"),
        ],
    )
    yield (
        "job_change",
        [f"我在{city}开过一家{item}店。", f"那家店已转让，我在{town}找到一份{work}的工作。"],
        [
            ("我之前做什么生意，现在做什么？", f"你之前在{city}开{item}店，现在在{town}做{work}。"),
            ("在哪儿开店的？当时卖的是什么？", f"你在{city}开店，卖{item}。"),
        ],
    )
    yield (
        "future",
        [f"目前我在{town}做{job}。", f"今年底有打算到{city}做{work}，还在准备。"],
        [
            ("我现在的工作和以后的计划分别是什么？", f"你目前在{town}做{job}，计划年底到{city}做{work}。"),
            ("我目前工作的城市和职业？", f"你现在在{town}做{job}。"),
        ],
    )
    yield (
        "change",
        [f"我从前很喜欢收藏{c}。", [f"近来改为收藏{d}。", f"去年起换成了搜集{d}。", f"现在收藏的是{d}。"][j]],
        [
            ("我收集的东西从哪种换到了哪种？", f"你以前收集{c}，现在收集{d}。"),
            ("我最近在收集什么？", f"你现在收集{d}。"),
        ],
    )
    yield (
        "activity_change",
        [f"我原来最爱{a}，今年开始改为{b}。"],
        [
            ("我最喜欢做的事怎么变了？", f"你原来最爱{a}，现在改成了{b}。"),
            ("从前我喜欢的那件事是什么？", f"你以前喜欢{a}。"),
        ],
    )
    yield (
        "pet",
        [f"我家有只{pet}叫{nick}。", f"{who}有只{animal}，小名叫{label}。"],
        [
            (f"我养的{pet}叫什么？", f"你的{pet}叫{nick}。"),
            (f"说说我和{who}的宠物分别叫什么？", f"你的{pet}叫{nick}，{who}的{animal}叫{label}。"),
        ],
    )
    yield (
        "names",
        [f"我姓方，同学们一般叫我{nick}。", f"跟我聊天的时候，还是请叫我{label}。"],
        [
            ("你打算怎么叫我呀？", f"我会叫你{label}。"),
            ("大家过去叫我什么，我想让你怎么叫我？", f"以前大家叫你{nick}，你希望我叫你{label}。"),
        ],
    )
    yield (
        "address",
        [f"在公司请喊我{nick}。", f"我们两个私下说话就叫我{label}吧。"],
        [
            ("在办公室你会怎样称呼我？", f"在公司我会喊你{nick}。"),
            ("没别人在场，叫我什么合适？", f"私下我会叫你{label}。"),
        ],
    )
    yield (
        "food",
        [f"我点{food}喜欢多放{spice}，一点{addon}也不要。", f"{who}爱吃的是{dish}。"],
        [
            ("能给一句我自己向服务员点餐时说的话吗？", f"请给我一份{food}，多放{spice}，不要加{addon}。"),
            ("我吃东西要避开哪样？", f"你说的是{addon}。"),
        ],
    )
    yield (
        "avoid",
        [f"我不吃{spice}。", f"{who}不喜欢{addon}，但我吃{addon}没问题。"],
        [
            ("我自己点单，记得哪样不能放？", f"请不要放{spice}。"),
            (f"我和{who}的忌口有区别吗？", f"你不吃{spice}，{who}不喜欢{addon}。"),
        ],
    )
    yield (
        "allergy",
        [f"我吃{addon}会过敏。", f"{who}最喜欢的是{spice}。"],
        [
            ("外出吃饭，我要先和店员说什么？", f"告诉店员你对{addon}过敏，确认配料和交叉接触风险。"),
            (f"我的过敏原是{addon}还是{spice}？", f"你对{addon}过敏。"),
        ],
    )
    cond = ("无糖", "少糖") if index % 2 else ("去冰", "少冰")
    if topping > extra:
        cond = cond[::-1]
    yield (
        "restriction",
        [f"喝{drink}，我只点{cond[0]}，不能是{cond[1]}。", f"我朋友常点{cup}。"],
        [
            ("按我本人的习惯点一杯，怎么备注？", f"一杯{drink}，{cond[0]}。"),
            ("我要求的那种喝法是什么？", f"{cond[0]}。"),
        ],
    )
    yield (
        "order",
        [f"{drink}我喜欢喝热的，千万不要加{topping}。", f"{who}的习惯和我正好相反。"],
        [
            ("按我的喜好，给柜台说一句下单的话。", f"请给我一杯热{drink}，不加{topping}。"),
            ("我这杯里别放什么？", f"别放{topping}。"),
        ],
    )
    yield (
        "correction",
        [f"我说我特别喜欢{food}。", f"更正一下，那个说的是{who}，我自己爱吃{dish}。"],
        [
            (f"是我爱吃{food}吗？", f"不是，爱吃{food}的是{who}。你爱吃{dish}。"),
            ("我最喜欢的食物是哪一样？", f"你喜欢{dish}。"),
        ],
    )
    yield (
        "relative",
        [f"{other}每次都买{food}。", f"我不吃{food}，我特别爱吃的是{dish}。"],
        [
            ("如果我一个人在外面吃饭，你给我推荐什么？", f"我会给你推荐{dish}。"),
            (f"常买{food}的是谁？", f"是{other}。"),
        ],
    )
    yield (
        "unknown",
        [f"我家{pet}叫{nick}。", f"我平时很喜欢{a}。"],
        [
            (f"还记得{unknown}吗？", "你还没有告诉我这件事。"),
            ("我养的宠物叫什么，我的工作是什么？", f"你的{pet}叫{nick}。你的工作我还不知道。"),
        ],
    )
    yield (
        "insufficient",
        [f"我是在{city}做{job}的。", f"以前在{town}住过。"],
        [
            (f"你知道{unknown2}吗？", "你没有提到，我不清楚。"),
            ("你还记得我喜欢的甜品吗？只知道工作也请直说。", f"你在{city}做{job}，没有提过喜欢的甜品。"),
        ],
    )


def build(seed=552):
    lex = json.loads(SOURCE.read_text(encoding="utf8"))
    rng = random.Random(seed)
    seen = set()
    examples = []
    keys = (
        "roles",
        "hobbies",
        "cities",
        "jobs",
        "products",
        "colors",
        "collections",
        "food",
        "ingredients",
        "toppings",
        "animals",
        "names",
        "drinks",
        "actions",
        "time",
        "unknown",
    )
    for i in range(PAIR_COUNT):
        chosen = [rng.sample(lex[k], 2) for k in keys]
        for flip in range(2):
            names = [(a, b) if not flip else (b, a) for a, b in chosen]
            for label, lines, questions in tasks(i, names):
                facts = list(lines)
                if i % 4 == 0:
                    facts.insert(len(facts) // 2, lex["distractor"][i % len(lex["distractor"])])
                positions = sorted(rng.sample(range(1, 24), len(facts)))
                rows = [dict(turn=j, text=s) for j, s in zip(positions, facts, strict=True)]
                for q, expected in questions:
                    content = messages(rows, q)
                    prompt = content[-1]["content"]
                    if prompt in seen or not expected.strip():
                        raise ValueError(prompt)
                    seen.add(prompt)
                    examples.append(
                        dict(messages=content, reply=expected, request_family=f"memory_{i:02d}", source=label)
                    )
    return examples


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, default=HERE / "train_memory.jsonl")
    args = ap.parse_args()
    data = build()
    payload = "".join(json.dumps(r, ensure_ascii=False, separators=(",", ":")) + "\n" for r in data).encode(
        "utf8"
    )
    if args.out.exists() and args.out.read_bytes().replace(b"\r\n", b"\n") != payload:
        ap.error("请使用未占用的新路径")
    if not args.out.exists():
        args.out.write_bytes(payload)
    print(len(data), hashlib.sha256(payload).hexdigest())


if __name__ == "__main__":
    main()
