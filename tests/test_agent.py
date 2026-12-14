"""智能体流程的单元测试：用假模型检查各开关是否真的改变了行为。"""
import os
import tempfile
import unittest

from dawn.agent import Agent
from tests.fakes import FakeLLM

HOSTILE = {"valence": -0.8, "arousal": 0.7, "hostility": 0.9, "importance": 0.5}
KIND = {"valence": 0.6, "arousal": 0.4, "hostility": 0.0, "importance": 0.3}
FACT = {"valence": 0.3, "novelty": 0.6, "importance": 0.8}


class AgentTest(unittest.TestCase):
    """对话流程。"""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()

    def tearDown(self):
        self.tmp.cleanup()

    def make(self, appraisals, name="a", **kw):
        llm = FakeLLM(appraisals)
        return llm, Agent(llm, os.path.join(self.tmp.name, name), **kw)

    def test_hostility_changes_mode_and_generation(self):
        llm, ag = self.make([HOSTILE] * 3)
        infos = [ag.respond("你真是个废物")[1] for _ in range(3)]
        self.assertEqual(infos[-1]["mode"], "set_boundary")
        last = llm.reply_calls()[-1]
        self.assertLessEqual(last["max_new_tokens"], 90)
        self.assertIn("边界", last["messages"][0]["content"])

    def test_state_off_ignores_hostility(self):
        llm, ag = self.make([HOSTILE] * 3, use_state=False)
        for _ in range(3):
            _, info = ag.respond("你真是个废物")
        self.assertEqual(info["mode"], "neutral")
        self.assertNotIn("【我现在的内部状态】", llm.reply_calls()[-1]["messages"][0]["content"])
        self.assertEqual(ag.state.frustration, 0.0)

    def test_memory_is_injected_when_relevant(self):
        llm, ag = self.make([FACT] + [{}] * 6, history_turns=1)
        ag.respond("我叫小林，在做航天工程师")
        for _ in range(4):
            ag.respond("嗯嗯随便聊聊吧")
        ag.respond("你还记得我做什么工作吗，航天那个")
        self.assertIn("航天", llm.reply_calls()[-1]["messages"][0]["content"].split("【我记得的相关往事】")[-1])

    def test_memory_off_does_not_inject(self):
        llm, ag = self.make([FACT] + [{}] * 6, history_turns=1, use_memory=False)
        ag.respond("我叫小林，在做航天工程师")
        for _ in range(4):
            ag.respond("嗯嗯随便聊聊吧")
        ag.respond("你还记得我做什么工作吗，航天那个")
        self.assertNotIn("相关往事", llm.reply_calls()[-1]["messages"][0]["content"])

    def test_reflection_updates_self_model(self):
        llm, ag = self.make([{}] * 6, reflect_every=3)
        before = ag.self_model
        for _ in range(3):
            _, info = ag.respond("你好")
        self.assertTrue(info["reflected"])
        self.assertNotEqual(ag.self_model, before)
        self.assertIn("航天", ag.self_model)

    def test_self_off_never_reflects(self):
        _, ag = self.make([{}] * 6, reflect_every=2, use_self=False)
        before = ag.self_model
        for _ in range(4):
            _, info = ag.respond("你好")
        self.assertFalse(info["reflected"])
        self.assertEqual(ag.self_model, before)

    def test_state_survives_restart(self):
        _, ag = self.make([HOSTILE] * 2, name="same")
        for _ in range(2):
            ag.respond("你真是个废物")
        frustration, turn = ag.state.frustration, ag.turn
        _, ag2 = self.make([], name="same")
        self.assertEqual(ag2.turn, turn)
        self.assertAlmostEqual(ag2.state.frustration, frustration, places=2)
        self.assertEqual(len(ag2.memory.items), 2)

    def test_bad_appraisal_output_does_not_crash(self):
        llm, ag = self.make([])
        llm.appraisals = []
        original = llm.generate

        def broken(messages, **kw):
            if messages[0]["content"].startswith("你是一个情绪评估器"):
                return "我不知道怎么评估"
            return original(messages, **kw)

        llm.generate = broken
        reply, info = ag.respond("你好")
        self.assertTrue(reply)
        self.assertEqual(info["mode"], "neutral")


if __name__ == "__main__":
    unittest.main()
