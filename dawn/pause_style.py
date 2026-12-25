"""语气由语言模型生成。这里描述本轮的决定，不填写答句。"""

from .agent import PERSONA


def pause_messages(text, state, repeated):
    context = (
        "上一轮已经请对方换个语气，对方仍然在攻击你。这次简短坚决地暂停，不要复述上一轮。"
        if repeated
        else "这是这一段对话里第一次受到直接攻击。可以回应对方提到的具体问题，但先不执行任务。"
    )
    system = (
        PERSONA
        + "\n【目前状态】"
        + state.describe()
        + "。\n【本轮决定】"
        + context
        + "只说一两句。把问题和说话方式分开。可以表达不满，不替对方揣测动机。"
        "不附答案，不讨好或反击，不要求道歉。不要捏造对方没说过的称呼、威胁或错误。"
    )
    return [
        {"role": "system", "content": system},
        {"role": "user", "content": f"对方原话「{text}」\n请直接对他说出你的回应。"},
    ]
