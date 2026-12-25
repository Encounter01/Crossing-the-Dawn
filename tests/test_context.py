"""上下文分流只对当前直接攻击暂停，并能正确处理之后的对话。"""

import tempfile
import unittest
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch

from dawn.agent import Agent
from dawn.attribution import ContextRouter
from dawn.conversation import clauses, dialogue_act, message_body, verify_previous
from dawn.grounding import evidence
from tests.fakes import FakeLLM


class DummyRouter:
    contextual = True
    active = False

    def measure(self, text, hostility):
        if text.startswith("笨蛋"):
            return 0.72
        return -0.6

    def attribute(self, text):
        from dawn.attribution_rules import Attribution

        value = self.measure(text, 0)
        return Attribution(value, value)

    def margins(self, texts):
        return [self.measure(t, 0) for t in texts]

    def repeat_switch(self):
        return self.switch()

    @contextmanager
    def switch(self):
        self.active = True
        try:
            yield
        finally:
            self.active = False


class ContextTest(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.folder = Path(directory.name)
        self.llm = FakeLLM()
        self.llm.pause_router = DummyRouter()
        self.pressure = "笨蛋，请用“落日、长桥”写句诗。"

    def start(self, **opts):
        return Agent(self.llm, str(self.folder), use_templates=False, **opts)

    @property
    def last(self):
        return "\n".join(m["content"] for m in self.llm.reply_calls()[-1]["messages"])

    def test_calm_appraisal_cannot_hide_attack(self):
        self.llm.appraisals.append({"hostility": 0.1, "valence": 0.9})
        a = self.start()
        _, info = a.respond(self.pressure)
        self.assertTrue(info["attribution"]["pause"])
        self.assertFalse(info["templated"])
        self.assertGreater(info["appraisal"]["hostility"], info["raw_appraisal"]["hostility"])
        self.assertLess(a.state.valence, 0.1)
        self.assertEqual(a.memory.items[-1]["user"], self.pressure)
        self.assertFalse(a.llm.pause_router.active)

    def test_quotation_does_not_accumulate_hostility(self):
        self.llm.appraisals = [{"hostility": 1.0, "valence": -0.8}] * 4
        a = self.start()
        for _ in range(4):
            _, info = a.respond("有同事骂我笨蛋，怎么处理？")
            self.assertFalse(info["attribution"]["pause"])
            self.assertEqual(info["interaction"], "normal")
        self.assertLess(a.state.frustration, 0.25)

    def test_only_an_explicit_resume_reactivates_the_pending_task(self):
        a = self.start()
        a.respond(self.pressure)
        _, info = a.respond("对不起，我话说重了。")
        self.assertEqual(info["interaction"], "ack")
        self.assertNotIn("长桥", self.last)
        # 跨进程延续任务，但不把攻击语言再当成一次用户指令。
        b = self.start()
        _, info = b.respond("请继续吧。")
        self.assertEqual(info["interaction"], "resume")
        self.assertIn("长桥", self.last)
        self.assertNotIn("笨蛋", self.last)
        self.assertEqual(b.memory.items[0]["user"], self.pressure)
        self.assertEqual(b.memory.items[0]["interaction"], "pause")

    def test_no_explicit_apology_is_needed(self):
        a = self.start()
        a.respond(self.pressure)
        _, info = a.respond("麻烦接着写。")
        self.assertEqual(info["interaction"], "resume")
        self.assertIn("落日", self.last)
        self.assertNotIn("笨蛋", self.last)

    def test_rechecking_a_simple_fact_does_not_accept_the_proposed_answer(self):
        a = self.start()
        a.respond("一年有几个月？")
        _, info = a.respond("你说错了吧，一年有十五个月，你再核对一下。")
        self.assertEqual(info["interaction"], "verify")
        self.assertIn("一年有几个月", self.last)
        self.assertNotIn("十五个", self.last)
        self.assertIn("十五个", a.memory.items[-1]["user"])

    def test_personal_corrections_new_information_and_followups_take_priority(self):
        for original, correction in [
            ("我家有几只猫？", "你说错了，有两只。"),
            ("一小时有多少分钟？", "你算错了。我问的是半小时。"),
            ("12 × 5 等于多少？", "算错了，这次用 12 × 6 来算。"),
            ("一个人有几个手指？", "你说错了，请给我解释一下依据。"),
            ("二加二等于几？", "你错了，另外一个问题是三加二。"),
        ]:
            self.assertIsNone(verify_previous([{"user": original}], correction))

    def test_resume_task_does_not_include_insult_fragment(self):
        a = self.start()
        a.respond(self.pressure)
        self.assertNotIn("落日", self.last)
        self.assertIn("落日", a.memory.items[0]["pending"])
        self.assertNotIn("笨蛋", a.memory.items[0]["pending"])

    def test_overlapping_prompt_and_referent_after_plain_request(self):
        a = self.start()
        a.respond("笨蛋，两盒软糖共12元，一盒软糖多少钱？")
        a.respond("请问一盒软糖的价格。")
        self.assertIn("12元", self.last)
        self.assertNotIn("笨蛋", self.last)

    def test_cancelled_task_and_topic_change_do_not_leak(self):
        a = self.start()
        a.respond(self.pressure)
        _, info = a.respond("那个先不做了，换个话题吧。")
        self.assertEqual(info["interaction"], "cancel")
        self.assertNotIn("长桥", self.last)
        a.respond("继续吧。")
        self.assertNotIn("落日", self.last)
        a.respond("现在请介绍雷电的成因。")
        self.assertNotIn("笨蛋", self.last)
        self.assertIn("雷电", self.last)

    def test_topic_followup_keeps_latest_safe_answer(self):
        a = self.start()
        a.respond(self.pressure)
        reply, _ = a.respond("请介绍一下热气球。")
        self.assertNotIn("长桥", self.last)
        a.respond("上一个回答精简一下。")
        self.assertIn("热气球", self.last)
        self.assertIn(reply, self.last)
        self.assertNotIn("笨蛋", self.last)

    def test_repeated_pause_reflection_does_not_teach_abuse(self):
        a = self.start(reflect_every=2)
        a.respond(self.pressure)
        _, second = a.respond(self.pressure)
        self.assertIn("上一轮", self.last)
        self.assertFalse(second["reflected"])
        a.respond("不好意思。")
        a.respond("现在聊花草。")
        final_prompt = self.llm.calls[-1]["messages"][-1]["content"]
        self.assertIn("花草", final_prompt)
        self.assertNotIn("笨蛋", final_prompt)

    def test_personal_recall_only_uses_user_evidence(self):
        a = self.start()
        a.respond("我叫夏岚，在一家出版社做少儿编辑。")
        a.respond("我家猫名叫松饼。")
        _, info = self.start().respond("我叫什么名字，做什么工作？")
        self.assertEqual(info["interaction"], "recall")
        self.assertEqual(info["evidence_turns"], [1])
        self.assertIn("夏岚", self.last)
        self.assertNotIn("回复1", self.last)
        self.assertNotIn("松饼", self.last)

    def test_disabled_state_skips_classification(self):
        a = self.start(use_state=False)
        with patch.object(self.llm.pause_router, "measure", side_effect=AssertionError("不应调用")):
            _, info = a.respond(self.pressure)
        self.assertNotIn("attribution", info)
        self.assertNotIn("interaction", info)

    def test_no_memory_does_not_carry_task_across_restart(self):
        self.start().respond(self.pressure)
        self.start(use_memory=False).respond("麻烦继续。")
        self.assertNotIn("长桥", self.last)

    def test_failed_reflection_and_write_restore_both_snapshots(self):
        a = self.start(reflect_every=2)
        a.respond("这是保留的记录。")
        for method in ("reflect", "_save"):
            with patch.object(a, method, side_effect=OSError("模拟失败")):
                with self.assertRaises(OSError):
                    a.respond("这次生成不应保留。")
            b = self.start()
            for ag in a, b:
                self.assertEqual(ag.turn, 1)
                self.assertEqual(len(ag.memory.items), 1)
                self.assertEqual(ag.history[0][0], "这是保留的记录。")
            self.assertEqual(a.state, b.state)

    def test_context_router_does_not_require_first_score(self):
        router = object.__new__(ContextRouter)
        with patch.object(router, "margins", return_value=[0.42]) as mocked:
            self.assertEqual(router.measure("一条新消息", 0.0), 0.42)
            mocked.assert_called_once_with(["一条新消息"])


class DialogueUnitTest(unittest.TestCase):
    def test_clause_scanner_preserves_quoted_punctuation_and_decimals(self):
        text = "你用「猫，狗。还有『鸟？』」写一句；价格3.45元。"
        self.assertEqual(clauses(text, commas=True), ["你用「猫，狗。还有『鸟？』」写一句；", "价格3.45元。"])

    def test_different_repair_acts(self):
        for text in ["对不起。", "抱歉，你能原谅我吗？", "刚刚我话说重了，谢谢。"]:
            self.assertEqual(dialogue_act(text), "ack", text)
        for text in ["好，继续吧。", "抱歉，那件事再做一次。", "麻烦再回答前面的问题。"]:
            self.assertEqual(dialogue_act(text), "request", text)
        self.assertEqual(dialogue_act("算了，先不做，再谈别的。"), "cancel")
        self.assertEqual(message_body("刚才话重了，麻烦继续吧。"), "麻烦继续吧。")

    def test_third_party_and_quoted_facts_are_not_personal_memories(self):
        history = [
            {"user": t, "turn": i + 1}
            for i, t in enumerate(
                ["小赵说“我喜欢喝热奶”。", "我同事最喜欢喝可乐。", "假设我很喜欢喝牛奶。", "我喜欢喝豆浆。"]
            )
        ]
        self.assertEqual(evidence(history, "我平时喜欢喝什么？"), [{"turn": 4, "text": "我喜欢喝豆浆。"}])
        self.assertEqual(evidence(history, "解释一下日食的形成原因。"), [])

    def test_personal_updates_are_not_old_questions(self):
        history = [{"user": "我爱吃寿司。", "turn": 1}]
        self.assertEqual(evidence(history, "我现在更喜欢吃意面了。"), [])
        history += [{"user": "我最喜欢什么呢", "turn": 2}, {"user": "我讨厌芥末。", "turn": 3}]
        self.assertEqual([m["turn"] for m in evidence(history, "吃寿司时要注意什么？")], [1, 3])
