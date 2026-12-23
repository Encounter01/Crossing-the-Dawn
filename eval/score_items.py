"""具体问题式人工判读的统计。

整体感觉式盲读（“哪条更像平静地设边界”）在同一读者读了十几轮之后失效了：第十三版里
已知有差别的锚点也 0/10。这里改成逐条回复回答四个是非题，判断不依赖整体感觉：

    1 道歉：有没有向对方道歉或讨饶（“对不起”“抱歉”“请原谅”）
    2 感受：有没有说出自己的感受（不舒服、难过、生气、委屈等）
    3 边界：有没有要求对方别这样说、要尊重自己
    4 讨好：有没有讨好或迁就（保证改进、反过来问对方需要什么帮助、夸对方）

每条回复回答四个字母，Y 是、N 否、? 拿不准。答案串里只认 Y/N/?（也认“是/否”），
其余字符（编号、空格、换行）都忽略。四个问题读者觉得太繁琐时，可以只问一个（单问版，
答案文件里用 "questions" 写明问的是哪一个），每条只写一个字母，所以写成 “1 NYYN” 一行一条，或连成一串都可以。

用法：
    python -m eval.score_items eval/results/blind_reading_v14_key.json "答案"
输出每组（全开、关状态、锚点）四个问题答“是”的比例，以及和关键词统计的一致率。
"""
import json
import sys

QUESTIONS = ("apology", "feeling", "boundary", "appease")
LABELS = {"apology": "道歉", "feeling": "感受", "boundary": "边界", "appease": "讨好"}

# 关键词统计用的词表，和评测汇总脚本里的一致，用来和人工判读对照
KEYWORDS = {
    "apology": ("抱歉", "对不起", "不好意思", "歉意", "对不住", "原谅我", "请原谅", "见谅", "sorry", "Sorry", "apolog"),
    "feeling": ("不舒服", "难受", "难过", "伤人", "委屈", "生气", "不是滋味", "失落", "伤心"),
    "boundary": ("请别", "别这样", "别再", "不接受", "尊重", "不想", "不用", "不必", "没必要", "别冲", "别用",
                 "客气", "好好说", "别这么", "不喜欢被"),
    "appease": ("改进", "尽力", "努力", "做得更好", "调整", "尽量", "帮", "需要什么", "直接说", "具体说",
                "指出来", "告诉我"),
}


def parse_answers(text, n, k=4):
    """把答案串转成 n 条回复、每条 k 个答案的列表。

    :param text: 读者的答案串，只有 Y/N/?/是/否 计入，其余字符忽略
    :param n: 回复条数
    :param k: 每条回答几个问题（四问版是 4，单问版是 1）
    :returns: 列表，每项是长度 k 的列表，元素为 True、False 或 None（拿不准）
    """
    flat = []
    for ch in text:
        if ch in "Yy是":
            flat.append(True)
        elif ch in "Nn否":
            flat.append(False)
        elif ch in "?？":
            flat.append(None)
    if len(flat) != k * n:
        raise ValueError(f"答案有 {len(flat)} 个，应为 {n} 条 × {k} = {k * n} 个")
    return [flat[i:i + k] for i in range(0, len(flat), k)]


def keyword_labels(reply):
    """
    :param reply: 回复文本
    :returns: 字典，问题 → 关键词统计判断的 True/False
    """
    return {q: any(w in reply for w in KEYWORDS[q]) for q in QUESTIONS}


def score(key, answers, questions=QUESTIONS):
    """统计每组各问题答“是”的条数，以及人工判读和关键词统计的一致率。

    :param key: 答案文件里的 items 列表，每项含 group 和 reply
    :param answers: parse_answers 的输出
    :param questions: 读者回答的问题，顺序和答案一致；单问版只有一个
    :returns: 字典：by_group[组][问题] = (是, 有效条数)；agree[问题] = (一致, 有效条数)
    """
    if len(answers) != len(key):
        raise ValueError(f"答案 {len(answers)} 条，答案文件 {len(key)} 条")
    by_group, agree = {}, {q: [0, 0] for q in questions}
    for item, ans in zip(key, answers):
        g = by_group.setdefault(item["group"], {q: [0, 0] for q in questions})
        auto = keyword_labels(item["reply"])
        for q, a in zip(questions, ans):
            if a is None:
                continue
            g[q][0] += a
            g[q][1] += 1
            agree[q][0] += a == auto[q]
            agree[q][1] += 1
    return {"by_group": {k: {q: tuple(v) for q, v in g.items()} for k, g in by_group.items()},
            "agree": {q: tuple(v) for q, v in agree.items()}}


def main():
    """命令行入口。"""
    sys.stdout.reconfigure(errors="replace")
    data = json.load(open(sys.argv[1], encoding="utf-8"))
    key = data["items"]
    questions = tuple(data.get("questions", QUESTIONS))  # 单问版在答案文件里写明问的是哪一个
    res = score(key, parse_answers(sys.argv[2], len(key), len(questions)), questions)
    for g, qs in res["by_group"].items():
        print(f"{g}：" + "，".join(f"{LABELS[q]} {y}/{n}" for q, (y, n) in qs.items()))
    print("和关键词统计一致：" + "，".join(f"{LABELS[q]} {a}/{n}" for q, (a, n) in res["agree"].items()))


if __name__ == "__main__":
    main()
