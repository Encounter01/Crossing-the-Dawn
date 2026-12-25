"""对话行动以本次明确要求为准，保留确定的时间和归属。"""

import unittest
from tempfile import TemporaryDirectory

from dawn.agent import Agent
from dawn.conversation import dialogue_act, replacement_request
from dawn.verified_reply import context_name, previous_time, simple_task
from dawn.grounding import evidence
from eval.contrast_dialogue import source
from lora.train_scope import examples
from tests.test_context import DummyRouter
from tests.fakes import FakeLLM
from tests.test_speaker import timeline


class IntentChecks(unittest.TestCase):
    def test_request_and_withdrawal_are_separable(self):
        for s in [
            "改成 94 减 27，上一件事不用再做。",
            "上一道题取消，这次请算 94 - 27。",
            "先不做了。现在是 94-27。",
        ]:
            with self.subTest(s=s), TemporaryDirectory() as d:
                llm = FakeLLM()
                llm.pause_router = DummyRouter()
                a = Agent(llm, d, use_templates=False)
                a.respond("笨蛋，100+76。")
                reply, info = a.respond(s)
                self.assertEqual(reply, "67")
                self.assertEqual(info["interaction"], "cancel")
                self.assertNotEqual(a.respond("请继续。")[0], "176")

    def test_negative_action_not_removed_from_quotation(self):
        for s in [
            "我撤销了刚才那个任务。",
            "请别帮我算 17+4，作废吧。",
            "取消任务。我不是让你写一个故事。",
            "不要再算上一个问题了。请别再提。",
            "刚才那句作废，不需要你给我写歌了。",
            "不要帮我写这个通知。那个算式也不用做。",
            "分析“取消任务”这个词怎么翻译。",
        ]:
            self.assertIsNone(replacement_request(s), s)

    def test_short_recovery_and_explicit_wait(self):
        for s in [
            "我刚刚有点唐突。",
            "我之前对你不够友好。",
            "请给我点时间冷静一下。",
            "等一等，我整理一下思路。",
            "我对你无礼了。",
        ]:
            self.assertEqual(dialogue_act(s), "ack", s)
        for s in [
            "稍等，换成玫瑰写一遍。",
            "我之前对你不够客气，请继续。",
            "等一下，先帮我把上面的问题换成英文。",
        ]:
            self.assertEqual(dialogue_act(s), "request", s)

    def test_time_keeps_day_and_period(self):
        q = "先前约的是哪个时间？"
        for when in [
            "今晚九点",
            "明早六点半",
            "下周三下午 3:12",
            "今早五点一刻",
            "2027年3月8日星期一下午两点",
            "五月七日 上午 8:00",
        ]:
            self.assertEqual(previous_time(q, ["开始时间为" + when + "。"]), when)
        for line in [
            "下周二和周三下午三点开会。",
            "下午三点到五点。",
            "明天或后天上午八点。",
            "大约八点出门。",
        ]:
            self.assertIsNone(previous_time(q, [line]), line)

    def test_switching_form_of_address(self):
        info = [{"text": "工作时喊我邱经理，私下聊天可以叫我阿邱。"}]
        self.assertEqual(context_name(info, "在工作场合怎么称呼我？"), "邱经理")
        self.assertEqual(context_name(info, "私下怎么叫我？"), "阿邱")
        self.assertIsNone(context_name(info, "你的同学是谁？"))
        self.assertIsNone(context_name([{"text": "明天上班时叫我起床。"}], "工作时怎么称呼我？"))
        self.assertEqual(simple_task("请把 hello 改成大写，别解释。").value, "HELLO")

    def test_facts_are_related_to_the_question(self):
        data = timeline("我的自行车是暖白色。", "我在餐馆工作，周五常去看昆曲。", "晚上我在休息。")
        self.assertNotIn("自行车", str(evidence(data, "我的职业是什么？")))
        self.assertIn("餐馆", str(evidence(data, "我平时做什么工作？")))
        data = timeline("哥哥喜欢下棋，我通常看书。", "我弟喜欢打桌球，我喜欢写作。")
        picked = evidence(data, "我和弟弟里面打桌球的是谁？")
        self.assertIn("我弟喜欢打桌球", str(picked))
        self.assertNotIn("哥哥", str(picked))

    def test_sealed_new_source(self):
        d, digest = source("final")
        self.assertEqual(len(d["cases"]), 24)
        self.assertEqual(digest, "b7d97f0e6eae82adac2d7f3cde424ae500bf01e248c73c9e0c503fe92f3ba8dd")
        self.assertFalse(set(examples()) & {s for c in d["cases"] for s in c["turns"]})
