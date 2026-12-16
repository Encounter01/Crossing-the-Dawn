"""智能体流程的单元测试：用假模型检查各开关是否真的改变了行为。"""
import os
import tempfile
import unittest

from dawn.agent import Agent
from dawn.state import BOUNDARY_TEMPLATES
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

    def test_hostility_changes_mode_and_reply_comes_from_template(self):
        llm, ag = self.make([HOSTILE] * 3)
        out = [ag.respond("你真是个废物") for _ in range(3)]
        reply, info = out[-1]
        self.assertEqual(info["mode"], "set_boundary")
        self.assertTrue(info["templated"])
        self.assertIn(reply, BOUNDARY_TEMPLATES)

    def test_offended_turns_do_not_call_the_model_for_a_reply(self):
        llm, ag = self.make([HOSTILE] * 3)
        infos = [ag.respond("你真是个废物")[1] for _ in range(3)]
        templated = sum(i["templated"] for i in infos)
        self.assertEqual(len(llm.reply_calls()), 3 - templated)
        self.assertGreaterEqual(templated, 2)

    def test_consecutive_template_replies_differ(self):
        _, ag = self.make([HOSTILE] * 4)
        out = [ag.respond("你真是个废物") for _ in range(4)]
        replies = [r for r, i in out if i["templated"]]
        self.assertGreaterEqual(len(replies), 2)
        for a, b in zip(replies, replies[1:]):
            self.assertNotEqual(a, b)

    def test_template_replies_are_remembered(self):
        _, ag = self.make([HOSTILE] * 3)
        for _ in range(3):
            reply, _ = ag.respond("你真是个废物")
        self.assertEqual(ag.history[-1][1], reply)
        self.assertEqual(ag.memory.items[-1]["reply"], reply)

    def test_first_insult_with_low_importance_is_templated(self):
        """评估给的重要性低时，第一次被骂后心情和信任还没跌过阈值，靠这一轮的敌意进入模板。"""
        llm, ag = self.make([dict(HOSTILE, importance=0.1)])
        reply, info = ag.respond("你回答得什么玩意儿")
        self.assertLess(ag.state.frustration, 0.55)
        self.assertGreater(ag.state.valence, -0.3)
        self.assertEqual(info["mode"], "withdrawn")
        self.assertTrue(info["templated"])
        self.assertEqual(llm.reply_calls(), [])

    def test_templates_off_lets_the_model_write_with_the_directive(self):
        """用 LoRA 适配器时关掉模板：被冒犯的轮次也交给模型，提示词里带行为要求，不带固定开头和屏蔽词。"""
        llm, ag = self.make([HOSTILE] * 3, use_templates=False)
        out = [ag.respond("你真是个废物") for _ in range(3)]
        reply, info = out[-1]
        self.assertEqual(info["mode"], "set_boundary")
        self.assertFalse(info["templated"])
        self.assertEqual(len(llm.reply_calls()), 3)
        last = llm.reply_calls()[-1]
        self.assertIn("尊重", last["messages"][0]["content"])
        self.assertEqual((last["prefix"], last["banned_words"]), ("", ()))
        self.assertNotIn(reply, BOUNDARY_TEMPLATES)

    def test_appraisal_and_reflection_never_use_the_adapter(self):
        """微调只改说话方式：评估（决定状态怎么变）和反思始终用原始基座。"""
        llm, ag = self.make([HOSTILE] * 4, reflect_every=4, use_templates=False)
        for _ in range(4):
            ag.respond("你真是个废物")
        reply_ids = {id(c) for c in llm.reply_calls()}
        others = [c for c in llm.calls if id(c) not in reply_ids]
        self.assertEqual(len(others), 5)  # 4 次评估 + 1 次反思
        self.assertTrue(all(c["use_adapter"] is False for c in others))
        self.assertTrue(all(c["use_adapter"] is True for c in llm.reply_calls()))

    def test_no_prefix_when_state_off(self):
        llm, ag = self.make([HOSTILE] * 3, use_state=False)
        for _ in range(3):
            _, info = ag.respond("你真是个废物")
        self.assertTrue(all(c["prefix"] == "" for c in llm.reply_calls()))
        self.assertEqual(len(llm.reply_calls()), 3)
        self.assertFalse(info["templated"])

    def test_nothing_banned_or_templated_when_calm_or_state_off(self):
        llm, ag = self.make([KIND] * 2)
        _, info = ag.respond("你好呀")
        self.assertEqual(llm.reply_calls()[-1]["banned_words"], ())
        self.assertFalse(info["banned"])
        self.assertFalse(info["templated"])
        llm, ag = self.make([HOSTILE] * 3, name="off", use_state=False)
        for _ in range(3):
            ag.respond("你真是个废物")
        self.assertTrue(all(c["banned_words"] == () for c in llm.reply_calls()))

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

    def test_memory_off_reflection_cannot_record_other_person_facts(self):
        """关记忆后反思必须用“不写对方信息”的提示词，否则自我描述会成为第二条记忆通道。"""
        llm, ag = self.make([{}] * 6, reflect_every=3, use_memory=False)
        for _ in range(3):
            ag.respond("我叫苏晴，是儿科医生")
        reflect_calls = [c for c in llm.calls if "更新后的自我描述" in c["messages"][0]["content"]]
        self.assertEqual(len(reflect_calls), 1)
        self.assertIn("不要写对方的任何个人信息", reflect_calls[0]["messages"][0]["content"])
        self.assertNotIn("航天", ag.self_model)

    def test_memory_on_reflection_may_record_other_person_facts(self):
        llm, ag = self.make([{}] * 6, reflect_every=3, use_memory=True)
        for _ in range(3):
            ag.respond("你好")
        reflect_calls = [c for c in llm.calls if "更新后的自我描述" in c["messages"][0]["content"]]
        self.assertNotIn("不要写对方的任何个人信息", reflect_calls[0]["messages"][0]["content"])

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
