"""跨话题与条件更新的针对性回归。"""

import unittest

from dawn.grounding import evidence, personal_excerpt
from dawn.quantity import quantity_answer
from dawn.verified_reply import previous_time


class FollowupTest(unittest.TestCase):
    def test_other_speaker_is_not_a_user_fact(self):
        self.assertEqual(personal_excerpt("我爱喝青柠汽水，小蔡更喜欢酸奶。"), "我爱喝青柠汽水")
        self.assertEqual(personal_excerpt("我妹妹喜欢烙饼，我自己更爱吃烤馍。"), "我自己更爱吃烤馍。")
        self.assertEqual(personal_excerpt("我听说他在做平面设计。"), "")
        self.assertEqual(personal_excerpt("同学说“我喜欢吃酸奶”。"), "")
        self.assertEqual(personal_excerpt("我下个月出差到大连。"), "我下个月出差到大连。")

    def test_newest_information_has_evidence(self):
        rows = [
            dict(turn=i + 1, user=s) for i, s in enumerate(["我以前在上海做会计。", "我现在在长沙当设计师。"])
        ]
        self.assertEqual([m["turn"] for m in evidence(rows, "我现在在哪工作？")], [2])
        rows = [dict(turn=1, user="我通常会点鲜虾面，张清更喜欢饺子。")]
        result = evidence(rows, "按我的口味推荐吃点什么？")
        self.assertIn("鲜虾面", result[0]["text"])
        self.assertNotIn("饺子", result[0]["text"])

    def test_explicit_constraint_is_not_dropped(self):
        rows = [dict(turn=1, user="我从小就不能吃芒果。")]
        self.assertIn("芒果", evidence(rows, "点餐时我应该注意什么？")[0]["text"])

    def test_time_is_quoted_not_invented(self):
        self.assertEqual(previous_time("之前约好什么时候？", ["维修时间是周六下午两点。"]), "周六下午两点")
        for q, ctx in [
            ("之前约好几点？", ["我两点到，你四点到。"]),
            ("之前几点到哪里？", ["到学校是周二三点。"]),
            ("请帮我写个之前的时间通知。", ["明天三点。"]),
            ("刚才换算成24小时制结果是什么？", ["下午两点半。"]),
            ("明天会下雨吗？", ["下周三上午八点见。"]),
        ]:
            self.assertIsNone(previous_time(q, ctx))

    def test_factual_statement_plus_later_question(self):
        history = [{"user": "货架上有六盒铅笔，每盒12支。"}, {"user": "刚才说错，实际是七盒。"}]
        self.assertEqual(quantity_answer("总共多少支？", history).value, "84")
        self.assertIsNone(quantity_answer("另一个问题有几个人？", history))
        self.assertIsNone(quantity_answer("如果每盒再加上三支，一共有几支？", history))
