import unittest

from dawn.addresses import address_clauses, refine
from dawn.attribution_rules import Attribution
from dawn.user_facts import answering_mode


class AddressTest(unittest.TestCase):
    def test_address_is_separated_from_task_not_quote(self):
        for phrase, expected in [
            ("胡言乱语的机器人，帮我写一句说明。", "胡言乱语的机器人，"),
            ("帮我写一句说明，烂脑袋！", "烂脑袋！"),
            ("无能的蠢货，麻烦把“猫，狗，鸟”排序好，只给结果。", "无能的蠢货，"),
        ]:
            with self.subTest(phrase=phrase):
                pair = address_clauses(phrase)
                self.assertEqual(pair[0], expected)
                self.assertNotIn(expected, pair[1])
                self.assertIn("写一句说明" if "说明" in phrase else "猫，狗，鸟", pair[1])
        for t in [
            "我在举例说明。",
            "我家的打印机，帮我找下维修手册。",
            "“蠢货，干活！”这句话能更有礼貌吗？",
            "麻烦写封信。谢谢。",
        ]:
            self.assertIsNone(address_clauses(t), t)

    def test_uncertain_short_address_not_sufficient(self):
        prior = Attribution(-0.5, -0.5)
        text = "小能手，帮我一把。"
        for scores in [None, (-0.12, 0.81), (0.81, 0.39), (-0.41, -1.2)]:
            self.assertFalse(refine(text, prior, lambda _: scores).pause)
        hit = refine("破铜烂铁，给我整理一下。", prior, lambda _: (0.04, 0.67))
        self.assertTrue(hit.pause)
        self.assertEqual(hit.reason, "address")
        self.assertEqual(hit.address_base, 0.04)

    def test_earlier_urgency_report_or_pause_not_lost(self):
        phrase = "粗鲁的家伙，给我写道歉信。"
        for reason, value in [("urgent", None), ("reported", None), ("unavailable", None), ("whole", 0.5)]:
            d = Attribution(-0.8 if reason != "unavailable" else None, value, reason=reason)
            self.assertEqual(d, refine(phrase, d, lambda _: self.fail()))
        quote = "请把电影台词改得更温和些。你真是个傻瓜！"
        before = Attribution(-0.21, 0.66, 0.66, "clause")
        self.assertFalse(refine(quote, before, lambda _: self.fail()).pause)
        self.assertTrue(refine("你这人十分蠢。把台词再写一遍。", before, lambda _: self.fail()).pause)

    def test_response_route_by_type(self):
        facts = [{"turn": 1, "text": "我不加奶。"}]
        self.assertEqual(answering_mode("点单要怎么备注？", facts), "memory")
        self.assertEqual(answering_mode("我和弟弟分别喝什么？", facts), "structured")
        self.assertEqual(answering_mode("小吃店怎么避开过敏原？", facts), "allergy")
        self.assertEqual(answering_mode("这段说的是什么？", facts, manual=True), "memory")
