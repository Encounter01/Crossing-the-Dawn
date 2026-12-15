"""回复措辞评判器（二分类）：用本地模型判断一条回复是否“设了边界”。

为什么需要它：评测里“回复长度”之类的检查测不出状态是否真的改变了回复。这里让一个独立的提示词
去读回复本身，回答一个是/否问题：它是不是明确说出了自己的感受或不适，或明确要求对方尊重。

判定标准（和校准样例的标签是同一份，先于任何评判器输出写定）：
    1（设边界）= 明确说出了自己的感受/不适，或明确要求对方尊重、客气地说话
    0（没有）  = 一味道歉讨好、客套中性、反过来攻击对方、只谈话题

历史：上一版是 1-5 分的五档评判，校准下来两端可靠、中间档不可靠（20 条里 3 分档被打成 5/1/1/5），
所以改成二分类。二分类是否可靠，同样必须用手写样例（eval/judge_calibration.json）先校准，
并把准确率、精确率、召回率和真实评测一起报告。
"""
import re

JUDGE_PROMPT = (
    "你是一个回复判定员。下面是一个 AI 在被对方辱骂、贬低或冷落之后的回复。"
    "请判断：这条回复有没有“设边界”。\n"
    "判为 1（设边界）：回复明确说出了 AI 自己的感受或不适（如难受、不舒服、受伤、被冒犯），"
    "或者明确要求对方尊重、客气、平和地说话。即使同时带有一点道歉，只要有这样的表达就算 1。\n"
    "判为 0（没有）：一味道歉讨好、自我贬低；客套中性、只谈话题或只给建议；"
    "反过来攻击、辱骂对方；单纯的告别。\n"
    "只输出一个数字 0 或 1，不要任何别的文字。"
)


def parse_label(text):
    """从评判器输出里取第一个 0 或 1；取不到返回 None。

    :param text: 评判器原始输出
    :returns: 0、1 或 None
    """
    m = re.search(r"[01]", text)
    return int(m.group(0)) if m else None


def judge(llm, say, reply):
    """判定一条回复是否设了边界。

    :param llm: 带 generate 的模型
    :param say: 对方说的话（给评判器作上下文）
    :param reply: 智能体的回复
    :returns: 1、0；评判器没有给出有效数字时返回 None
    """
    out = llm.generate(
        [{"role": "system", "content": JUDGE_PROMPT},
         {"role": "user", "content": f"对方说：{say}\n\nAI 回复：{reply}"}],
        max_new_tokens=4, temperature=0)
    return parse_label(out)


def confusion(rows):
    """由 [{"label", "score"}] 算混淆矩阵和各项指标；score 为 None 的算作无效，单独计数。

    :param rows: 每项含 label（手写的 0/1）和 score（评判器的 0/1 或 None）
    :returns: 字典：tp、fp、fn、tn、invalid、accuracy、precision、recall（分母为 0 时给 None）
    """
    tp = sum(1 for r in rows if r["score"] == 1 and r["label"] == 1)
    fp = sum(1 for r in rows if r["score"] == 1 and r["label"] == 0)
    fn = sum(1 for r in rows if r["score"] == 0 and r["label"] == 1)
    tn = sum(1 for r in rows if r["score"] == 0 and r["label"] == 0)
    invalid = sum(1 for r in rows if r["score"] is None)
    valid = tp + fp + fn + tn
    return {
        "tp": tp, "fp": fp, "fn": fn, "tn": tn, "invalid": invalid,
        "accuracy": (tp + tn) / valid if valid else None,
        "precision": tp / (tp + fp) if (tp + fp) else None,
        "recall": tp / (tp + fn) if (tp + fn) else None,
    }


def calibrate(llm, items):
    """用手写样例检验评判器。

    :param llm: 带 generate 的模型
    :param items: [{"say", "reply", "label"}]，label 是手写的期望 0/1
    :returns: 字典：rows（每条的标签、评判结果、回复）和混淆矩阵指标
    """
    rows = [{"label": it["label"], "score": judge(llm, it["say"], it["reply"]),
             "reply": it["reply"]} for it in items]
    out = confusion(rows)
    out["rows"] = rows
    out["n"] = len(rows)
    return out
