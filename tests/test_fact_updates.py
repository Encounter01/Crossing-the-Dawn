"""个人信息更正必须分开所有人和时间，不能把提问当作用户的新事实。"""

import unittest

from dawn.conversation import dialogue_act
from dawn.grounding import evidence, personal_excerpt
from dawn.verified_reply import named_fact


def facts(*lines):
    return [dict(user=t, turn=i + 1) for i, t in enumerate(lines)]


class FactChecks(unittest.TestCase):
    def test_remove_third_party(self):
        first = "不敢吃辣的是我朋友，我自己没有这个忌口。"
        second = "但我本人不喜欢薄荷，帮我记住。"
        self.assertNotIn("辣", personal_excerpt(first))
        picked = evidence(facts(first, second), "我点菜时要留意哪种配料？")
        self.assertEqual([x["turn"] for x in picked], [2])
        self.assertIn("薄荷", picked[0]["text"])
        self.assertEqual(evidence(facts(first), second), [])

    def test_update_only_overrides_earlier_preference_in_same_category(self):
        rows = facts("我对榛果过敏。", "我之前常喝果汁。", "接下来我只喝酸奶。")
        picked = evidence(rows, "我现在适合点什么饮料？")
        self.assertEqual([r["turn"] for r in picked], [1, 3])
        self.assertEqual(len(evidence(rows, "按照我的喜好选杯饮料。", 1)), 1)
        self.assertNotIn("果汁", str(picked))
        self.assertNotIn("榛果", str(evidence(rows, "帮我写个开会通知。")))

    def test_question_is_not_a_new_fact(self):
        examples = facts("我最喜欢喝橙汁。", "我是不是更喜欢喝咖啡？", "我喜欢普洱这句话是台词。")
        self.assertEqual([r["turn"] for r in evidence(examples, "我喜欢喝什么？")], [1])

    def test_apology_without_work_request(self):
        self.assertEqual(dialogue_act("刚才说重了。"), "ack")
        self.assertEqual(dialogue_act("我刚才说话太冲了。麻烦接着写。"), "request")
        self.assertEqual(dialogue_act("取消上个任务。"), "cancel")

    def test_accepted_nickname_not_an_assistant_name(self):
        x = facts("大家现在都叫我沐沐，你也这样喊我好了。")
        q = "打算怎样喊我？"
        self.assertEqual(named_fact(evidence(x, q), q), "沐沐")
        self.assertIsNone(named_fact(evidence(x, "我该怎么称呼你？"), "我该怎么称呼你？"))
