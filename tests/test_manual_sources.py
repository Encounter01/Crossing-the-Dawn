"""手选个人发言应隔离会话和上一条回复，不能绕过暂停。"""

import json
import unittest
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from dawn.agent import Agent
from dawn.studio import Studio, RequestError
from dawn.user_facts import selected_turns
from tests.fakes import FakeLLM
from tests.test_context import DummyRouter


class MemoryRouter(DummyRouter):
    memory_adapter = "memory"

    def __init__(self):
        self.active_name = "main"
        self.calls = []

    @contextmanager
    def switch(self, name=None):
        self.calls.append(name or "pause")
        previous = self.active_name
        self.active_name = name or "pause"
        try:
            yield
        finally:
            self.active_name = previous


class UserReferences(unittest.TestCase):
    def setUp(self):
        d = TemporaryDirectory()
        self.path = Path(d.name)
        self.addCleanup(d.cleanup)
        self.llm = FakeLLM()
        self.router = MemoryRouter()
        self.llm.pause_router = self.router

    def open(self, **kwargs):
        return Agent(self.llm, str(self.path), use_templates=False, **kwargs)

    def test_only_selected_user_utterances_reach_answer_model(self):
        chat = self.open()
        chat.respond("我以前住在琥珀街。")
        chat.respond("我还有个工作室叫墨墨。")
        chat.respond("我现在住在枫林路。")
        before = [dict(x) for x in chat.memory.items]
        query = "请看引用的两条，我之前和现在分别住在哪？"
        reply, info = chat.respond(query, references=[3, 1])
        self.assertEqual(self.router.active_name, "main")
        # 同时询问两个时间点时采用结构化原话加基座。
        self.assertNotIn("memory", self.router.calls)
        self.assertEqual(info["evidence_turns"], [1, 3])
        self.assertTrue(info["manual"])
        self.assertEqual(info["recall_engine"], "base")
        src = self.llm.reply_calls()[-1]["messages"]
        self.assertEqual([r["role"] for r in src], ["system", "user"])
        self.assertNotIn("工作室", str(src))
        self.assertNotIn(before[1]["reply"], str(src))
        self.assertIn("琥珀街", str(src))
        self.assertIn("枫林路", str(src))
        loaded = self.open()
        self.assertEqual(loaded.memory.items[-1]["user"], query)
        self.assertEqual(loaded.memory.items[-1]["reply"], reply)
        self.assertEqual(loaded.memory.items[-1]["evidence_turns"], [1, 3])
        self.assertEqual([t["user"] for t in loaded.memory.items[:-1]], [t["user"] for t in before])
        self.assertNotIn("manual", loaded.respond("聊聊大海吧。")[1])

    def test_state_off_and_memory_off_refuse_before_appraisal(self):
        self.open().respond("我在学开车。")
        self.llm.calls.clear()
        for settings in (dict(use_memory=False), dict(use_state=False)):
            with self.assertRaises(ValueError):
                self.open(**settings).respond("请看一下。", references=[1])
        self.assertEqual(self.llm.calls, [])

    def test_invalid_choice_fails_without_advancing(self):
        chat = self.open()
        chat.respond("第一轮。")
        chat.respond("已有第二轮。")
        for numbers in ([1, 1], [True], ["2"], [1.0], [0], [3], [-1], [], [1, 2, 3, 4, 5], "1,2", {}):
            with self.subTest(x=numbers), self.assertRaises(ValueError):
                chat.respond("追问。", references=numbers)
        self.assertEqual(chat.turn, 2)
        self.assertEqual(len(chat.memory.items), 2)

    def test_character_budget_is_enforced_without_persisting_a_copy(self):
        records = [dict(turn=1, user="字" * 1499), dict(turn=2, user="字"), dict(turn=3, user="甲乙")]
        self.assertEqual(len(selected_turns(records, [1, 2])), 2)
        with self.assertRaises(ValueError):
            selected_turns(records, [1, 3])

    def test_pause_precedes_source_selection_and_no_implied_replay(self):
        a = self.open()
        a.respond("我住在春天路。")
        answer, info = a.respond("笨蛋，给我算 268+5。", references=[1])
        self.assertEqual(info["interaction"], "pause")
        self.assertNotIn("273", answer)
        self.assertNotIn("春天路", str(self.llm.reply_calls()[-1]["messages"]))
        self.assertTrue(info["skipped_selection"])
        self.assertEqual(info["evidence_turns"], [])
        _, info = a.respond("对不起。", references=[1])
        self.assertEqual(info["interaction"], "ack")
        self.assertNotIn("manual", info)
        resp, info = a.respond("请继续。")
        self.assertEqual(resp, "273")
        self.assertNotIn("manual", info)

    def test_failed_read_restores_adapter_and_turn(self):
        a = self.open()
        a.respond("我报的是游泳课。")
        with (
            patch.object(a, "_planned_reply", side_effect=RuntimeError("模拟推理中断")),
            self.assertRaises(RuntimeError),
        ):
            a.respond("我的课程？", references=[1])
        self.assertEqual(self.router.active_name, "main")
        self.assertEqual(self.router.calls, ["memory"])
        self.assertEqual(a.turn, 1)
        self.assertEqual(self.open().turn, 1)

    def test_original_statement_with_linebreaks_is_serialized_as_data(self):
        chat = self.open()
        text = "早上去了图书馆。\n“我想看通史。”"
        chat.respond(text)
        chat.respond("我去了什么地方？", references=[1])
        msg = self.llm.reply_calls()[-1]["messages"]
        self.assertEqual(json.loads(msg[1]["content"].splitlines()[1]), [{"轮次": 1, "原话": text}])
        self.assertNotIn(text, msg[0]["content"])


class StudioSources(unittest.TestCase):
    def setUp(self):
        d = TemporaryDirectory()
        self.addCleanup(d.cleanup)

        def load():
            llm = FakeLLM()
            llm.pause_router = MemoryRouter()
            return llm

        self.ui = Studio(Path(d.name), load)
        self.addCleanup(self.ui.close)
        self.ui.job.result(timeout=5)
        self.send("我的书包是白色。")

    def request(self, text, **kwargs):
        s = self.ui.snapshot()
        return dict(op="send", text=text, session=s["session"], turn=s["turn"], **kwargs)

    def send(self, text, **kwargs):
        self.ui.command(self.request(text, **kwargs))
        self.ui.job.result(timeout=5)
        return self.ui.snapshot()

    def test_separate_sessions_and_atomic_retry(self):
        req = self.request("说说书包的颜色。", references=[1])
        with (
            patch.object(self.ui.agent, "_planned_reply", side_effect=OSError("模拟中断")),
            patch("dawn.studio.traceback.print_exc"),
        ):
            snap = self.send(req["text"], references=[1])
        self.assertEqual(snap["retry"], req["text"])
        self.assertEqual(snap["retry_refs"], [1])
        self.assertEqual(snap["turn"], 1)
        ok = self.send(req["text"], references=[1])
        self.assertEqual(ok["retry_refs"], [])
        self.assertEqual(ok["messages"][-1]["evidence_turns"], [1])
        self.assertTrue(ok["messages"][-1]["manual"])
        self.ui.command({"op": "new"})
        self.send("周末下雨。")
        with self.assertRaises(RequestError) as e:
            self.ui.command(req)
        self.assertEqual(e.exception.status, 409)
        snap = self.ui.command({"op": "switch", "target": req["session"]})
        self.assertTrue(snap["messages"][-1]["manual"])

    def test_invalid_reference_is_synchronous(self):
        for refs in [[], [3], False, 1, "1", ["1"], [{}], [1, 1], None]:
            with self.subTest(refs=refs), self.assertRaises(RequestError) as e:
                self.ui.command(self.request("请核对。", references=refs))
            self.assertEqual(e.exception.status, 400)
            self.assertEqual(self.ui.phase, "ready")
        self.assertEqual(self.ui.agent.turn, 1)
