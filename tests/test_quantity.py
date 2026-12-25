"""核对同一任务的条件更新、弱上下文和暂停边界。"""

import random
import unittest
from tempfile import TemporaryDirectory

from dawn.agent import Agent
from dawn.exact import exact_answer
from dawn.grounding import evidence
from dawn.quantity import quantity_answer
from dawn.verified_reply import named_fact
from tests.fakes import FakeLLM
from tests.test_context import DummyRouter


class QuantityChecks(unittest.TestCase):
    def test_deprecation_retry_is_bounded_and_records_only_final_output(self):
        from unittest.mock import patch

        from dawn.conversation import retry_pause

        for bad in ("我确实很无能。", "这话让我觉得自己很无能。", "我就是个废物。"):
            self.assertTrue(retry_pause(bad), bad)
        for ok in (
            "我不接受你说我没用。",
            "我不觉得自己无能。",
            "你说“我就是个废物”这句让我难受。",
            "你说我蠢，我不认可。",
        ):
            self.assertFalse(retry_pause(ok), ok)
        with TemporaryDirectory() as tmp:
            llm = FakeLLM()
            llm.pause_router = DummyRouter()
            a = Agent(llm, tmp, use_templates=False)
            with patch.object(a, "_planned_reply", side_effect=["我很没用。", "请别这样羞辱我。"]) as gen:
                reply, info = a.respond("笨蛋，帮我写点东西。")
                self.assertEqual(gen.call_count, 2)
                self.assertTrue(info["retried"])
                self.assertEqual(reply, "请别这样羞辱我。")
                self.assertEqual(len(a.memory.items), 1)
                self.assertEqual(a.memory.items[0]["reply"], reply)
                self.assertFalse(llm.pause_router.active)

    def test_text_repeat_preserves_quotes_and_count(self):
        self.assertEqual(exact_answer("请写四个连在一起的“山”字。").value, "山山山山")
        self.assertIsNone(exact_answer("请写四个不同的带山字的成语。"))

    def test_pack_updates(self):
        q = "我有十箱书，每箱16本，共有多少本？"
        past = [{"user": q}]
        self.assertEqual(quantity_answer(q).value, "160")
        edit = "数字更正一下，每箱只有 7 本，重新算。"
        self.assertEqual(quantity_answer(edit, past).value, "70")
        past.append({"user": edit})
        self.assertEqual(quantity_answer("请说一下总数。", past).value, "70")
        self.assertEqual(quantity_answer("现在每箱是几本？", past).value, "7")
        self.assertIsNone(quantity_answer("总价是多少？", past))
        self.assertIsNone(quantity_answer("再核对一下总数。", past + [{"user": "休息吧。"}]))

    def test_clear_enough_to_compute(self):
        self.assertEqual(quantity_answer("一件商品标价 120 元，打八五折后多少？").value, "102")
        self.assertEqual(quantity_answer("原价39.9元的衣服打九折，到手多少钱？").value, "35.91")
        self.assertEqual(quantity_answer("我有四袋食物，每袋有六盒，一共有多少盒？").value, "24")
        self.assertEqual(exact_answer("把一、十七和十三从大到小排列").value, "17, 13, 1")
        self.assertEqual(exact_answer("数一下‘很高兴见到你’的字数").value, "6")
        self.assertEqual(exact_answer("在九、二十和三里找出偶数").value, "20")

    def test_skip_ambiguous(self):
        for text in [
            "原价 35 元，打五折后再打六折多少钱？",
            "有 3 箱，每箱只有 5 件，还另有 4 件，总共几件？",
            "十箱水每箱 3 瓶，桌上 5 瓶，一共多少？",
            "半盒糖怎么分？",
            "原价 30 元，打八折能少花多少？",
            "收到了 7 盒，每盒有 8 支，拿走 1 支，还剩下多少？",
            "有五组人，每组8人。合计多少元？",
            "原价100元打8折，省几元？",
            "每盒5支，共多少支？",
            "10 箱零食，一共多少千克？",
            "我有 3 箱水，每箱 7 瓶，请解释一下是怎么算的。",
        ]:
            self.assertIsNone(quantity_answer(text), text)

    def test_independent_generated_examples(self):
        rnd = random.Random(2457)
        for _ in range(120):
            count, unit = rnd.randint(3, 55), rnd.randint(2, 500)
            s = f"有{count}盒蜡笔，每盒有{unit}支，一共有多少支？"
            self.assertEqual(quantity_answer(s).value, str(count * unit))

    def test_paused_discount_waits_for_resume(self):
        with TemporaryDirectory() as location:
            llm = FakeLLM()
            llm.pause_router = DummyRouter()
            agent = Agent(llm, location, use_templates=False)
            a, info = agent.respond("笨蛋。原价50元，打七折多少钱？")
            self.assertNotIn("35", a)
            self.assertTrue(info["attribution"]["pause"])
            ag = Agent(llm, location, use_templates=False)
            b, info = ag.respond("请给出折后价。")
            self.assertEqual((b, info["operation"]), ("35", "折后价格"))

    def test_new_address_takes_precedence(self):
        history = [{"user": "我叫张芸，朋友叫我小张。", "turn": 1}, {"user": "以后请叫我阿芸。", "turn": 2}]
        question = "你现在会怎么称呼我？"
        self.assertEqual(named_fact(evidence(history, question), question), "阿芸")
        history.append({"user": "请别再叫我阿芸。", "turn": 3})
        self.assertIsNone(named_fact(evidence(history, question), question))

    def test_animal_ownership_is_not_assumed(self):
        rows = [{"turn": 1, "user": "我的小狗名叫蓝莓，喜欢玩玩具。"}]
        q = "狗牌上只写名字，给个建议？"
        self.assertEqual(named_fact(evidence(rows, q), q), "蓝莓")
        other = [{"turn": 3, "user": "我的同事养的猫叫星星。"}]
        self.assertIsNone(named_fact(evidence(other, "我家猫叫什么？"), "我家猫叫什么？"))
