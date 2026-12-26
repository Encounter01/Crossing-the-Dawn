"""对比同一人的改口、不同人的限制和恢复后的短消息。"""

import json
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from dawn.agent import Agent
from dawn.attribution import ContextRouter
from dawn.conversation import dialogue_act, pending_context, recall_plan
from dawn.evidence_pairs import recall_inputs, corrected_count
from dawn.verified_reply import declared_choice, resumed_answer, simple_task
from tests.fakes import FakeLLM
from tests.test_manual_sources import MemoryRouter
from tests.test_speaker import timeline
from tests.test_user_facts import FakeAdapters


class SourceCorrections(unittest.TestCase):
    def test_automatic_reminders_do_not_replace_the_chosen_value(self):
        for tail in ["，帮我记下来。", "，请记住。", "，帮我记一下", "，你帮我记录一下！"]:
            with self.subTest(tail=tail):
                raw = "以后我只喝大麦茶" + tail
                docs = timeline("我曾经喜欢可可。", raw)
                question = "按我现在的要求，给我点什么饮料？"
                chosen = recall_inputs(docs, question)
                self.assertEqual(declared_choice(chosen, question), "大麦茶")
                self.assertEqual([d["turn"] for d in chosen], [2])
                self.assertEqual(docs[-1]["user"], raw)

    def test_reminder_is_not_a_license_to_discard_conditions(self):
        query = "按我的口味，点什么？"
        for text in ["我只喝杏仁茶，但不能喝含糖的，记一下。", "我只喝杏仁茶或者乌龙茶，记住。"]:
            self.assertIsNone(declared_choice(recall_inputs(timeline(text), query), query))
        records = timeline("我只喝杏仁茶，别再记住了。")
        self.assertFalse(recall_inputs(records, query))

    def test_count_requires_related_user_facts_and_units(self):
        previous = "我登记还有12份没寄。"
        edit = "刚核对过，实际没寄的是14份。"
        q = "按我最后的记录，几份没寄？"
        self.assertTrue(corrected_count(previous, edit, q))
        for text in [
            "我同事核对了，实际没寄的是16份。",
            "他核对后，实际没寄的是18份。",
            "实际没寄的是14箱。",
            "我估计实际没寄的是9份。",
            "核对过，剩下11份没打印。",
            "实际没寄的是14份，还差2份。",
        ]:
            self.assertFalse(corrected_count(previous, text, q), text)
        notes = timeline(previous, edit)
        citations = recall_inputs(notes, q)
        self.assertEqual([t["turn"] for t in citations], [1, 2])
        self.assertEqual([t["turn"] for t in recall_inputs(notes, q, 1)], [2])
        notes[-1]["interaction"] = "pause"
        self.assertEqual([t["turn"] for t in recall_inputs(notes, q)], [1])
        self.assertNotIn("14份", str(recall_inputs(timeline(previous, "我刚买了雨衣。", edit), q)))

    def test_chronology_and_different_people(self):
        q = "我的业余爱好先后有什么变化？"
        history = timeline("过去我的业余爱好是跳街舞。", "现在换成练空竹了。")
        self.assertEqual([t["turn"] for t in recall_inputs(history, q)], [1, 2])
        history[1]["user"] = "我弟现在换成练空竹了。"
        self.assertNotIn("空竹", str(recall_inputs(history, q)))
        history = timeline("我和同学分别去参加培训。", "我去开封，他去乌镇。")
        q = "我和同学分别去什么地方？"
        self.assertEqual([t["turn"] for t in recall_inputs(history, q)], [1, 2])
        history[1]["user"] = "帮我给他写一封信。"
        self.assertNotIn("信", str(recall_inputs(history, q)))


class RestrictionRouter(unittest.TestCase):
    def setUp(self):
        self.llm = FakeLLM()
        self.router = self.llm.pause_router = MemoryRouter()
        self.router.restriction_adapter = "restriction"
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.folder = temp.name

    def new(self):
        return Agent(self.llm, self.folder, use_templates=False)

    def test_retracted_restriction_is_considered_across_reopen(self):
        a = self.new()
        a.respond("我一直不吃莴笋。")
        a.respond("之前那句话其实说的是我室友，我本人没有这个忌口。")
        _, info = self.new().respond("不吃莴笋的人是我吗？")
        self.assertEqual(info["evidence_turns"], [1, 2])
        self.assertEqual(info["recall_engine"], "restriction")
        self.assertEqual(self.router.calls[-1], "restriction")
        self.assertEqual(self.router.active_name, "main")
        self.assertIn("我室友", str(self.llm.reply_calls()[-1]["messages"]))
        self.assertEqual(self.new().memory.items[-1]["recall_engine"], "restriction")

    def test_two_conditions_survive_with_or_without_adapter(self):
        facts = [dict(turn=9, text="我点烤饼时不加蒜泥，要多加芝麻。")]
        q = "按我平时的口味跟店家怎么说？"
        for expected in ["restriction", "memory", "base"]:
            plan = recall_plan(self.router, q, facts)
            self.assertEqual(plan.recall_engine, expected)
            self.assertEqual(plan.use_adapter, expected != "base")
            self.assertIn("不加蒜泥，要多加芝麻", str(plan.messages))
            if expected != "base":
                setattr(self.router, expected + "_adapter", None)

    def test_allergy_and_compound_questions_remain_separate(self):
        facts = [dict(turn=1, text="我和姐姐都不吃花生，我是对花生过敏。", roles=True)]
        for manual in [True, False]:
            plan = recall_plan(self.router, "我对什么过敏？", facts, manual=manual)
            self.assertEqual(plan.recall_engine, "base")
            self.assertIn("交叉接触", plan.messages[0]["content"])
        facts = [dict(turn=2, text="我不吃豆芽，姐姐不能吃茄子。", roles=True)]
        self.assertEqual(recall_plan(self.router, "我和姐姐的忌口分别是什么？", facts).recall_engine, "base")
        facts = [dict(turn=3, text="我在学女排，妹妹则在练游泳。", roles=True)]
        self.assertEqual(recall_plan(self.router, "谁在练游泳？", facts).recall_engine, "memory")

    def test_manual_selection_keeps_full_original(self):
        a = self.new()
        utterance = "以后我只喝花茶，帮我记下来。"
        a.respond(utterance)
        _, info = a.respond("我只喝什么？", references=[1])
        self.assertTrue(info["manual"])
        prompt = self.llm.reply_calls()[-1]["messages"][1]["content"]
        self.assertEqual(json.loads(prompt.splitlines()[1])[0]["原话"], utterance)

    def test_loading_and_switching_is_independent(self):
        model = FakeAdapters()
        with patch("dawn.attribution.restore", return_value=()):
            router = ContextRouter(
                SimpleNamespace(adapter_dir="main", model=model), "head", "first", "repeat"
            )
        router.attach_recall("current")
        router.attach_recall("other", restrictions=True)
        self.assertEqual(router.memory_adapter, "memory")
        self.assertEqual(router.restriction_adapter, "restriction")
        with self.assertRaises(RuntimeError):
            with router.switch(router.restriction_adapter):
                self.assertEqual(model.active_adapter, "restriction")
                raise RuntimeError("推理中断")
        self.assertEqual(model.active_adapter, "default")
        with self.assertRaises(ValueError):
            router.attach_recall("other", restrictions=True)
        self.assertEqual(model.active_adapter, "default")


class PendingIntent(unittest.TestCase):
    def test_temporary_pause_and_permanent_cancellation_are_distinct(self):
        for s in [
            "我还没想好，先停一下。",
            "先停一停。",
            "稍微停一会儿。",
            "我刚才讲话太刻薄了。",
            "你别放在心上。",
        ]:
            self.assertEqual(dialogue_act(s), "ack", s)
        for s in ["算了，先停一下，我自己来。", "先停。", "先停一下，取消原来的要求。", "别继续了。"]:
            self.assertEqual(dialogue_act(s), "cancel", s)
        for s in ["照刚才说的做。", "我准备好了，继续吧。", "请按最初的要求来。", "现在麻烦你按原要求来。"]:
            self.assertEqual(dialogue_act(s), "request", s)
            self.assertEqual(resumed_answer(s, ["把 Hot 转换成大写，只回答单词。"]).value, "HOT")

    def test_exact_format_needs_a_full_request(self):
        self.assertEqual(simple_task("把‘平安 到家’后面加个句号。").value, "平安 到家。")
        self.assertEqual(simple_task("将‘海风’后面补个中文问号。").value, "海风？")
        for query in [
            "把‘平安到家’改得热情些，后面加个句号。",
            "把 COld 转换成小写，同时解释为什么。",
            "3 加 4，只回答单词。",
        ]:
            self.assertIsNone(simple_task(query))
        self.assertIsNone(resumed_answer("先不要照刚才说的做。", ["算 6 加 3。"]))

    def test_quoted_tone_and_task_content_are_preserved(self):
        msg = "请给顾先生写一句邀请。"
        for text in [msg + " 别磨蹭，", "动作快点！" + msg]:
            self.assertEqual(pending_context([dict(interaction="pause", pending=text)], None), [msg])
        for text in ["给顾先生捎话，别磨蹭。", "请把‘别磨蹭！’翻译成英文。", msg + "别写具体日期。"]:
            self.assertEqual(pending_context([dict(interaction="pause", pending=text)], None), [text])

    def test_no_implicit_resume_after_reopen(self):
        llm = FakeLLM()
        llm.pause_router = MemoryRouter()
        with TemporaryDirectory() as folder:
            a = Agent(llm, folder, use_templates=False)
            for text, action in [
                ("笨蛋，把‘下班见’结尾加个感叹号。", "pause"),
                ("我还没想好，先停一下。", "ack"),
                ("刚才的话你别放在心上。", "ack"),
            ]:
                response, event = a.respond(text)
                self.assertEqual(event["interaction"], action)
                self.assertFalse(event["operation"])
                self.assertNotIn("下班见！", response)
            b = Agent(llm, folder, use_templates=False)
            self.assertEqual(b.respond("我想好了，继续吧。")[0], "下班见！")
