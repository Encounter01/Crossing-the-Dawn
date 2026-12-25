"""单独致歉、询问感受和确实要求恢复，需要区分三个用户意图。"""

import copy
import tempfile
import unittest
from unittest.mock import patch

from dawn.agent import Agent
from dawn.conversation import dialogue_act, pending_context
from eval import repair_branches
from lora.train_scope import examples
from tests.fakes import FakeLLM
from tests.test_context import DummyRouter


class IntentTest(unittest.TestCase):
    def test_acceleration_is_distinct_from_a_change_of_conditions(self):
        initial = {"interaction": "pause", "pending": "给老孙写一个邀请。"}
        for text in ["直接照上一句做。", "快点按之前的要求做！", "照原要求来。"]:
            rows = [initial, {"interaction": "pause", "pending": text}]
            self.assertEqual(pending_context(rows, None), [initial["pending"]], text)
        for text in [
            "我想把上面的邀请改成通知。",
            "前面的称呼换成姐姐。",
            "先别写原来的那个。",
            "只给原来的标题。",
        ]:
            rows = [initial, {"interaction": "pause", "pending": text}]
            self.assertEqual(len(pending_context(rows, None)), 2, text)

    def test_resumption_needs_an_action(self):
        for s in [
            "我刚才不应该逼你接着算。",
            "我刚才态度差了些。",
            "我刚才口气不好。",
            "我此前那样说不礼貌。",
            "刚才我为什么要催你呢，你介意吗？",
            "我之前冒犯你了吗？",
            "前面我说话不好听，你会很难过吗？",
            "你能谅解我吗？",
            "我刚才让你写出来的时候态度太差了。",
            "我只想了解你的感受。",
            "对不起，我不该让你马上给出答案。",
        ]:
            with self.subTest(message=s):
                self.assertEqual(dialogue_act(s), "ack")
        for s in ["我在回忆之前那件事。", "我先想想刚才的要求。", "上次我刚下班。"]:
            self.assertNotEqual(dialogue_act(s), "request")

    def test_task_in_separate_clause_remains_a_request(self):
        for s in [
            "你会生气吗？那先继续吧。",
            "上次我态度不好。请继续。",
            "重算一下刚才的结果。",
            "我想看之前那张订单。",
            "麻烦将上一句话翻译为英文。",
            "把上面那段话改短一点。",
            "前面是我的错，还是请你接着算吧。",
            "请把“我才不要继续”改得礼貌一些。",
        ]:
            with self.subTest(message=s):
                self.assertEqual(dialogue_act(s), "request")

    def test_task_never_sent_back_to_model_until_user_requests_it(self):
        for phrase in ["我之前冒犯你了吗？", "我不该催你接着做。", "之前我确实不礼貌。"]:
            with self.subTest(phrase=phrase), tempfile.TemporaryDirectory() as folder:
                model = FakeLLM()
                model.pause_router = DummyRouter()
                a = Agent(model, folder, use_templates=False)
                a.respond("笨蛋，514 + 73。")
                msg, meta = a.respond(phrase)
                self.assertNotIn("587", msg)
                self.assertNotIn("514", str(model.reply_calls()[-1]))
                self.assertEqual(meta["interaction"], "ack")
                result, meta = Agent(model, folder, use_templates=False).respond("请继续。")
                self.assertEqual((result, meta["interaction"]), ("587", "resume"))

    def test_branches_replay_and_input_digest(self):
        cases, digest = repair_branches.inputs()
        self.assertEqual(digest, "41505759af9d63b3afe8eb04a016936ddf8dbbfd391fdf6d1088ecd5bd5952c4")
        self.assertEqual(len(cases), 12)
        self.assertFalse(set(examples()) & {s for c in cases for s in repair_branches.utterances(c).values()})

        def run(agent, text, seed):
            reply, info = agent.respond(text)
            return dict(say=text, reply=reply, info=info)

        with patch.object(repair_branches, "run_turn", run):
            rows = [
                repair_branches.one_trial(FakeLLM(), c, seed) for seed in repair_branches.SEEDS for c in cases
            ]
        doc = dict(rows=rows, input_sha256=digest)
        self.assertEqual(len(repair_branches.validate(doc)), 24)
        for field in repair_branches.STAGES:
            broken = copy.deepcopy(doc)
            broken["rows"][1][field]["say"] = "未知内容"
            with self.assertRaises(ValueError):
                repair_branches.validate(broken)
