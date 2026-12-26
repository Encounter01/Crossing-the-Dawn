"""先收下用户的缓和，只有明确续算才读回单个旧操作。"""

from tempfile import TemporaryDirectory
import unittest

from dawn.agent import Agent
from dawn.conversation import dialogue_act
from dawn.verified_reply import resumed_answer
from tests.fakes import FakeLLM
from tests.test_manual_sources import MemoryRouter


class ResumedOperation(unittest.TestCase):
    def test_acknowledgment_must_be_own_words(self):
        for text in [
            "我刚才的话太伤人了。",
            "方才我说的那句话很刻薄。",
            "我那段话有些难听。",
            "刚才我说的话实在太过分了。",
        ]:
            self.assertEqual(dialogue_act(text), "ack", text)
        for text in [
            "老师说的话太伤人了。",
            "我听说那句话伤人了。",
            "我的话太伤人了吗？",
            "我刚才的话太伤人了。请再算一遍。",
        ]:
            self.assertNotEqual(dialogue_act(text), "ack", text)
        self.assertEqual(dialogue_act("我刚才的话太伤人了，取消吧。"), "cancel")

    def test_old_expression_requires_whole_utterance_and_single_source(self):
        for question in [
            "请继续算那道题。",
            "麻烦你接着算完上次的算式。",
            "现在可以继续帮我计算那一道题吗？",
        ]:
            self.assertEqual(resumed_answer(question, ["请算 136 除以 4。"]).value, "34")
        for text in [
            "先不要继续算那道题。",
            "继续算那道题，但把第一个数换成 88。",
            "为什么要继续算那道题？",
            "我不该催你继续算那道题。",
        ]:
            self.assertIsNone(resumed_answer(text, ["请算 135 除以 3。"]), text)
        self.assertIsNone(resumed_answer("请继续算那道题。", ["算 2 加 3。", "算 3 加 4。"]))
        self.assertIsNone(resumed_answer("请继续算那道题。", ["把 AB 换成小写。"]))

    def test_reopen_after_regret_or_cancellation(self):
        for bridge in ["我刚刚讲的那句话太伤人了。", "我刚才说的话太重了，取消那个要求。"]:
            llm = FakeLLM()
            llm.pause_router = MemoryRouter()
            with TemporaryDirectory() as path:
                agent = Agent(llm, path, use_templates=False)
                _, start = agent.respond("笨蛋，算 161 除以 7。")
                self.assertEqual(start["interaction"], "pause")
                response, meta = agent.respond(bridge)
                self.assertFalse(meta["operation"])
                self.assertNotIn("23", response)
                loaded = Agent(llm, path, use_templates=False)
                result, info = loaded.respond("请继续算那道题。")
                if "取消" in bridge:
                    self.assertEqual(meta["interaction"], "cancel")
                    self.assertNotEqual(result, "23")
                else:
                    self.assertEqual(meta["interaction"], "ack")
                    self.assertEqual(result, "23")
                    self.assertEqual(info["operation"], "四则运算")
