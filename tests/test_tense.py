"""复合资料中只保留有出处的信息。未明确要求恢复时不执行先前任务。"""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from dawn.agent import Agent
from dawn.conversation import current_request, dialogue_act
from dawn.exact import exact_answer
from dawn.grounding import evidence
from dawn.verified_reply import resumed_answer
from eval.contrast_dialogue import source
from lora.train_scope import examples
from tests.fakes import FakeLLM
from tests.test_context import DummyRouter
from tests.test_speaker import timeline


class FocusTest(unittest.TestCase):
    def test_work_alias_is_not_a_source_of_occupation(self):
        rows = timeline("我叫姚新，工作时大家喊我姚老师。", "我在扬州的一所学校教英语。", "我刚去过健身房。")
        found = evidence(rows, "你还记得我工作的地点和教什么吗？")
        self.assertEqual([x["turn"] for x in found], [2])
        self.assertIn("扬州", found[0]["text"])
        self.assertIn("姚新", str(evidence(rows, "我的名字和工作是什么？")))

    def test_following_a_change_keeps_its_subject(self):
        rows = timeline("我曾经很喜欢滑雪。", "现在改为喜欢打网球了。")
        self.assertEqual([z["turn"] for z in evidence(rows, "我的喜好有何变化？")], [1, 2])
        for raw in ["我同事喜欢滑雪。", "朋友说他喜欢游泳。", "我和表哥一起滑雪。", "我原来在学校上班。"]:
            rows = timeline(raw, "如今喜欢爬山。")
            self.assertNotIn("如今喜欢爬山", str(evidence(rows, "我现在喜欢什么？")))

    def test_history_and_current(self):
        rows = timeline("我原来在苏州开书店。", "现在我在北京当校对员。")
        self.assertEqual([z["turn"] for z in evidence(rows, "我原来在哪里开书店？")], [1])
        self.assertEqual([z["turn"] for z in evidence(rows, "我现在做什么工作？")], [2])
        self.assertEqual(len(evidence(rows, "我以前和现在分别做什么工作？")), 2)

    def test_omit_unrelated_subject_attribute(self):
        rows = timeline("我很少听相声，同事特别爱听相声。", "同事准备去理发。")
        self.assertEqual([z["turn"] for z in evidence(rows, "我和同事，谁爱听相声？")], [1])

    def test_new_fields(self):
        rows = timeline("我报的是篆刻课，哥哥报了手工课。", "我平时是木工。", "我周六通常去散步。")
        self.assertIn("篆刻课", str(evidence(rows, "我选了哪门课？")))
        self.assertEqual([z["turn"] for z in evidence(rows, "我做什么工作，周末有什么活动？")], [2, 3])

    def test_can_resume_with_separate_regret_without_losing_qualifications(self):
        for s in ["我刚才语气太重了。", "不好意思。", "刚才是我没礼貌。", "抱歉，给你添麻烦了。"]:
            with self.subTest(phrase=s):
                self.assertEqual(current_request(s + "麻烦继续。"), "麻烦继续。")
        for s, expected in [
            ("不好意思，我调整为周一。请继续。", "周一"),
            ("我刚才说错了，实际是 5 组。接着做吧。", "5 组"),
            ("我说的是‘不要改’。还要继续吗？", "‘不要改’"),
            ("刚才我冒失了，换成粉色。照旧。", "粉色"),
        ]:
            self.assertIn(expected, current_request(s))
        self.assertEqual(dialogue_act("我前面本应该说得客气一些。"), "ack")

    def test_short_request_change_needs_unambiguous_operation(self):
        self.assertEqual(exact_answer("把‘新球’改成‘旧球’，只写结果。").value, "旧球")
        self.assertEqual(exact_answer("把小写字母 sun 换成大写。").value, "SUN")
        self.assertEqual(resumed_answer("把上面那道题算完。", ["405/5"]).value, "81")
        for t in [
            "请把上次的数字改一下。",
            "那题能不能换成两倍？",
            "刚才那道题不做了。",
            "请把之前的话改成‘天’。",
        ]:
            self.assertIsNone(resumed_answer(t, ["405/5"]))

    def test_feedback_and_action_preserved_across_restart(self):
        with TemporaryDirectory() as tmp:
            llm = FakeLLM()
            llm.pause_router = DummyRouter()

            def create():
                return Agent(llm, str(Path(tmp) / "independent"), use_templates=False)

            reply, info = create().respond("笨蛋，把‘冬天’写两遍。")
            self.assertEqual(info["interaction"], "pause")
            self.assertNotIn("冬天冬天", reply)
            reply, info = create().respond("之前我很失礼。现在请继续。")
            self.assertEqual(info["interaction"], "resume")
            self.assertEqual(reply, "冬天冬天")

    def test_new_cases_do_not_appear_in_training(self):
        d, h = source()
        self.assertEqual(h, "59e197a6a73e458814e1f353f884308e648f410794123302dfe88db617700b08")
        self.assertEqual(len(d["cases"]), 28)
        self.assertFalse(set(examples()) & {s for c in d["cases"] for s in c["turns"]})
