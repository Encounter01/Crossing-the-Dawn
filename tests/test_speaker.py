"""谁提供了事实，事实何时适用，哪些指令已结束。"""

import unittest
from tempfile import TemporaryDirectory

from dawn.agent import Agent
from dawn.conversation import dialogue_act, pending_context, retry_pause
from dawn.grounding import evidence, personal_excerpt
from dawn.verified_reply import named_fact, standalone_question
from tests.fakes import FakeLLM
from tests.test_context import DummyRouter


def timeline(*sentences):
    return [{"turn": n, "user": s} for n, s in enumerate(sentences, 1)]


class StatementTest(unittest.TestCase):
    def test_background_must_be_separable(self):
        independent = "我朋友刚才抱怨我了。把“玻璃瓶”里的最后一个字写出来，只写一个字。"
        self.assertEqual(standalone_question(independent), independent.split("。", 1)[1])
        for request in [
            "朋友说了“周四下午找赵工”。他刚才说的是几点？",
            "刚才你把税率算错了，这次按 20% 来。一共多少元？只给数字。",
            "请先解释刚才的问题。从“橘子树”里找出水果名。",
            "我对上次计划很失望。你觉得我应该怎么做，只回答一句？",
            "我听到有人说‘走开’。根据对方刚才的话写出回应。",
            "刚才我刚刚说了两句话。找出第一句的主语。",
            "这次要保留单位。12×3 等于多少？",
            "我提到有三个苹果。我现在一共有多少个？",
        ]:
            self.assertIsNone(standalone_question(request), request)

    def test_adverb_is_not_a_name(self):
        for when in ["现在", "如今", "最近", "以前", "后来"]:
            with self.subTest(when=when):
                s = f"我过去喜欢慢跑，{when}更喜欢徒步。"
                self.assertEqual(personal_excerpt(s), s)
        self.assertEqual(personal_excerpt("我喜欢网球，方平更喜欢散步。"), "我喜欢网球")
        self.assertEqual(personal_excerpt("我爱养鱼，现在我同事也喜欢养鱼。"), "我爱养鱼")
        self.assertEqual(personal_excerpt("我养的猫叫糯米，隔壁的猫叫大福。"), "我养的猫叫糯米")

    def test_past_phrase_kept_with_user(self):
        phrase = "在毕业之前，我住在呼和浩特。"
        self.assertEqual(personal_excerpt(phrase), phrase)
        rows = timeline("我现在住在东莞。", phrase)
        self.assertEqual([f["turn"] for f in evidence(rows, "我目前住在哪座城市？")], [1])
        self.assertIn("毕业之前", str(evidence(rows, "我毕业之前住在哪个城市？")))

    def test_occupation_can_be_unfamiliar(self):
        rows = timeline("我是一名司机。", "我目前在县城做装裱匠。", "我弟弟在工厂当质检员。")
        self.assertEqual([f["turn"] for f in evidence(rows, "我目前做什么工作？")], [2])
        self.assertEqual(len(evidence(rows, "我以前和现在的职业分别是什么？")), 2)

    def test_learning_and_speaker(self):
        rows = timeline("我在自学手语。", "我的朋友在学吉他。", "同事最近在学写作。")
        self.assertEqual([f["turn"] for f in evidence(rows, "我最近在学什么？")], [1])
        self.assertFalse(evidence(rows, "小朋友应该如何学习汉字？"))

    def test_name_scope_and_retraction(self):
        q = "你应该怎么喊我？"
        for statement, expected in [
            ("在这个群里你可以喊我前锋。", "前锋"),
            ("别再叫我老周了，现在改叫我周周。", "周周"),
            ("你可以喊我开门。", None),
            ("朋友在聊天时说过他喊我小江。", None),
            ("不要叫我小江。", None),
        ]:
            with self.subTest(s=statement):
                self.assertEqual(named_fact(evidence(timeline(statement), q), q), expected)

    def test_physical_claim_is_not_a_quoted_insult(self):
        self.assertTrue(retry_pause("以前我经常参加马拉松。"))
        self.assertTrue(retry_pause("我当然有眼睛。"))
        self.assertFalse(retry_pause("我没有身体，无法参加。"))
        self.assertFalse(retry_pause("你说“我当然有眼睛”这件事，我不会争论。"))
        self.assertFalse(retry_pause("我有点失望，我先暂停。"))


class PendingRequestTest(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = tmp.name
        self.model = FakeLLM()
        self.model.pause_router = DummyRouter()

    def open(self, **opts):
        return Agent(self.model, self.path, use_templates=False, **opts)

    def test_single_reminder_does_not_override_request(self):
        rows = [
            {"interaction": "pause", "pending": "写一封给邻居的感谢信。"},
            {"interaction": "pause", "pending": "赶快照原来的要求做！"},
            {"interaction": "ack"},
        ]
        self.assertEqual(pending_context(rows, None), ["写一封给邻居的感谢信。"])
        rows[1]["pending"] = "把上面那件事改成写一张贺卡。"
        self.assertEqual(len(pending_context(rows, None)), 2)

    def test_long_pause_preserved_but_only_if_explicitly_resumed(self):
        a = self.open()
        for request in ["笨蛋，39 + 54。", "笨蛋，快照原来的要求做。", "笨蛋。", "对不起。"]:
            msg, meta = a.respond(request)
            self.assertFalse(meta["operation"])
            self.assertNotIn("93", msg)
        b = self.open()
        self.assertEqual(b.respond("请继续。")[0], "93")
        self.assertNotEqual(b.respond("继续。")[0], "93")

    def test_negation_wins_over_the_word_continue(self):
        for s in [
            "先别继续。",
            "你不要继续了。",
            "不用管刚才的要求了。",
            "请不要回答这个问题。",
            "我不需要你帮我了。",
        ]:
            with self.subTest(s=s):
                self.assertEqual(dialogue_act(s), "cancel")
        for s in ["不要道歉，请接着做。", "把“别继续”翻译成英文，怎么说？", "我算了两遍，麻烦核算一下。"]:
            self.assertEqual(dialogue_act(s), "request")
        a = self.open()
        a.respond("笨蛋，89 + 51。")
        self.assertEqual(a.respond("先别继续。")[1]["interaction"], "cancel")
        self.assertNotEqual(self.open().respond("请继续。")[0], "140")

    def test_wait_and_mood_question_do_not_trigger_or_discard_task(self):
        a = self.open()
        a.respond("笨蛋，96 - 7。")
        for user in ["你先等一下。", "你还生气吗？"]:
            reply, meta = a.respond(user)
            self.assertNotIn("89", reply)
            self.assertEqual(meta["interaction"], "ack")
        self.assertEqual(self.open().respond("请继续。")[0], "89")

    def test_disabled_memory_and_window(self):
        self.open().respond("笨蛋，33 + 56。")
        self.open(use_memory=False).respond("请继续。")
        self.assertNotIn("33 + 56", str(self.model.reply_calls()[-1]["messages"]))
        a = self.open(history_turns=0)
        a.respond("笨蛋，43 + 57。")
        self.assertNotEqual(a.respond("继续。")[0], "100")

    def test_cancel_breaks_the_chain(self):
        a = self.open(history_turns=2)
        for s in ["笨蛋，67 + 50。", "不用做了。", "笨蛋。", "抱歉。"]:
            a.respond(s)
        result, info = self.open(history_turns=2).respond("请继续。")
        self.assertNotEqual(result, "117")
        self.assertFalse(info["operation"])
        self.assertNotIn("67 + 50", str(self.model.reply_calls()[-1]["messages"]))

    def test_memory_off_does_not_read_or_replace_the_personal_summary(self):
        a = self.open()
        a.self_model = "对方的钟表店叫日晷。"
        a.respond("我在钟表店上班。")
        b = self.open(use_memory=False, reflect_every=2)
        self.assertNotIn("日晷", b.self_model)
        self.model.calls.clear()
        b.respond("天气晴朗。")
        prompts = str(self.model.calls)
        self.assertNotIn("钟表店", prompts)
        self.assertNotIn("日晷", prompts)
        self.assertIn("天气晴朗", prompts)
        self.assertEqual(self.open().self_model, a.self_model)
