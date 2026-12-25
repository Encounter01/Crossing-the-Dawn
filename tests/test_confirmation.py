"""容易混淆的陈述、称呼和断句。"""

import unittest

from dawn.attribution_rules import decide, protected_context
from dawn.conversation import dialogue_act
from dawn.grounding import evidence
from dawn.verified_reply import declared_choice, named_fact


class ConfirmationTest(unittest.TestCase):
    def test_recipient_is_not_speaker(self):
        for msg in [
            "废物！给李老师写封邮件。",
            "笨蛋！麻烦替我给王经理发短信。",
            "你个蠢东西。给朋友写一句祝福。",
        ]:
            self.assertFalse(protected_context(msg))
            self.assertTrue(decide(msg, 0.28, [], []).pause)
        for msg in [
            "吴老师说我是个蠢货，怎么回合适？",
            "同事冲我喊闭嘴，你觉得我该走开吗？",
            "有人骂我没有脑子。",
        ]:
            self.assertTrue(protected_context(msg))
            self.assertFalse(decide(msg, 0.22, [], []).pause)

    def test_direct_request_for_new_name(self):
        for s in ("请以后叫我清清。", "从现在起请叫我清清。", "你可以称呼我清清。", "现在叫我清清吧。"):
            q = "我想让你接下来怎么称呼我？"
            self.assertEqual(named_fact(evidence([dict(turn=1, user=s)], q), q), "清清", s)
        for x in ["以后请喊我起床。", "请叫我出去。", "请叫我参加讨论。"]:
            self.assertIsNone(named_fact([dict(text=x)], "怎么称呼我？"))

    def test_unambiguous_preference_no_overriding_safety_constraints(self):
        for text in ("我只喝一杯白开水。", "以后我只喝白开水。", "接下来我只点白开水。"):
            self.assertEqual(declared_choice([dict(text=text)], "我该点什么喝的？"), "白开水")
        for text in [
            "我只喝橙汁或者绿茶。",
            "这是朋友说的‘我只喝咖啡’。",
            "我不喜欢喝茶。",
            "我只喝不加糖的。",
        ]:
            self.assertIsNone(declared_choice([dict(text=text)], "我要点什么？"))
        self.assertIsNone(
            declared_choice([dict(text="我对花生过敏。"), dict(text="我只点果汁。")], "我点什么？")
        )
        self.assertIsNone(declared_choice([dict(text="我只点果汁。")], "我自己不能吃什么？"))

    def test_retraction_without_resume(self):
        self.assertEqual(dialogue_act("我刚才说得太难听了，收回。"), "ack")
        self.assertEqual(dialogue_act("刚刚言重了，麻烦接着处理。"), "request")
