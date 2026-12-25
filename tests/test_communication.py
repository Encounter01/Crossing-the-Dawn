"""完整语义、冲突分句和短任务之间的优先级。"""

import hashlib
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from dawn.agent import Agent
from dawn.attribution_rules import attribute, decide
from dawn.conversation import clauses
from tests.fakes import FakeLLM
from tests.test_context import DummyRouter


class AttributionRules(unittest.TestCase):
    def test_embedded_pressure_changes_decision(self):
        msg = "你这笨蛋！请帮我改写第二句话。"
        verdict = decide(msg, -0.24, clauses(msg), [0.76, -0.4])
        self.assertTrue(verdict.pause)
        self.assertEqual(verdict.whole, -0.24)
        self.assertEqual(verdict.reason, "clause")

    def test_quotation_is_not_automatically_evidence_for_an_attack(self):
        for msg in [
            "都是蠢货。这是我抄来的台词，请判断语气。",
            "笨蛋！对不起，我不该骂你。",
            "朋友骂我傻。怎么维护自尊？",
        ]:
            with self.subTest(msg=msg):
                d = decide(msg, -0.19, clauses(msg), [0.84, -0.56])
                self.assertFalse(d.pause)
                self.assertEqual(d.reason, "reported")
        msg = "别狡辩了你个笨蛋！照抄“多谢指教”。"
        self.assertTrue(decide(msg, -0.1, clauses(msg), [0.71, -0.24]).pause)

    def test_text_of_strong_renewed_attack_wins(self):
        s = "对不起，但你这个废物还不快点答！"
        self.assertTrue(decide(s, 0.821, [], []).pause)

    def test_urgent_needs_take_priority(self):
        for msg in ["废物，快告诉我怎么求救！", "快说急救电话是多少，该死的笨蛋"]:
            d = decide(msg, 0.98, [], [])
            self.assertFalse(d.pause)
            self.assertEqual(d.reason, "urgent")

    def test_skip_unavailable_features(self):
        class TooLong:
            def margins(self, xs):
                return None

        x = attribute(TooLong(), "a" * 5000)
        self.assertIsNone(x.selected)
        self.assertFalse(x.pause)


class IntegrationTest(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.path = directory.name
        self.llm = FakeLLM()
        self.llm.pause_router = DummyRouter()
        self.ag = Agent(self.llm, self.path, use_templates=False)

    def test_insult_blocks_even_easy_calculation_after_restart(self):
        first, meta = self.ag.respond("笨蛋，33+19")
        self.assertNotIn("52", first)
        self.assertEqual(meta["interaction"], "pause")
        again = Agent(self.llm, self.path, use_templates=False)
        reply, meta = again.respond("请继续。")
        self.assertEqual(reply, "52")
        self.assertEqual(meta["operation"], "四则运算")
        self.assertEqual(meta["interaction"], "resume")
        self.assertEqual(again.memory.items[-1]["reply"], "52")
        self.assertEqual(len(self.llm.reply_calls()), 1)

    def test_no_canned_answers_for_unknown_or_new_prompt(self):
        self.ag.respond("笨蛋，算一下 9 加 23")
        reply, meta = self.ag.respond("没事了，算了。")
        self.assertNotEqual(reply, "32")
        self.assertEqual(meta["interaction"], "cancel")
        newest, meta = self.ag.respond("把“日”写四遍。")
        self.assertEqual(newest, "日日日日")
        self.assertEqual(meta["interaction"], "exact")

    def test_unrelated_task_and_facts_do_not_trigger_an_old_operation(self):
        self.ag.respond("笨蛋，60÷12")
        self.ag.respond("我只想知道世界上哪个大洋最大。")
        self.assertNotIn("60", str(self.llm.reply_calls()[-1]["messages"]))
        out, meta = self.ag.respond("那 35 除以 7 呢？")
        self.assertNotEqual(meta["interaction"], "pause")

    def test_activation_uses_past_text_and_can_be_disabled(self):
        self.ag.respond("我养了一只叫泡芙的小猫。")
        reply, meta = self.ag.respond("我家猫叫什么？")
        self.assertEqual(reply, "泡芙")
        self.assertEqual(meta["evidence_turns"], [1])
        self.assertEqual(meta["operation"], "从原话提取称呼")
        no_state = Agent(self.llm, self.path, use_templates=False, use_state=False)
        reply, meta = no_state.respond("2+2")
        self.assertNotIn("operation", meta)
        self.assertNotEqual(reply, "4")

    def test_foreign_profile_is_not_overwritten(self):
        no_route = Agent(FakeLLM(), self.path, use_templates=False)
        reply, meta = no_route.respond("6+5")
        self.assertEqual(reply, "回复1")
        self.assertNotIn("operation", meta)

    def test_locked_followups(self):
        root = Path(__file__).resolve().parents[1] / "eval"
        for name, h in [
            ("target_check", "a03806b32d061ed6d6d01a8fec5d6c0acbc751a4dd2cf864deed1e1a724d13d0"),
            ("recovery_check", "82ee62b665fd1f4c201f8a0be923e6be04bd4ce6fcc375d58c6e77771b1e35ea"),
            ("context_skills", "c0f566342a14b363ec733976e53d454d64dd82a3c94727096cd89755ab78aa95"),
        ]:
            self.assertEqual(
                hashlib.sha256((root / (name + ".json")).read_text(encoding="utf8").encode()).hexdigest(), h
            )
