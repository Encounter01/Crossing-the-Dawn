"""试聊存档、工作线程和容错，不接触真实个人存档。"""

import json
import threading
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from dawn.studio import HTML, RequestError, Studio
from tests.fakes import FakeLLM
from tests.test_context import DummyRouter


class StudioTest(TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name)
        self.ui = self.make()

    def make(self):
        def load():
            llm = FakeLLM()
            llm.pause_router = DummyRouter()
            return llm

        ui = Studio(self.path, load)
        self.addCleanup(ui.close)
        ui.job.result(timeout=5)
        self.assertEqual(ui.phase, "ready")
        return ui

    def send(self, text):
        snapshot = self.ui.snapshot()
        req = {"op": "send", "session": snapshot["session"], "turn": snapshot["turn"], "text": text}
        now = self.ui.command(req)
        self.assertEqual(now["phase"], "generating")
        self.ui.job.result(timeout=5)
        return self.ui.snapshot()

    def test_new_switch_and_restart(self):
        a = self.send("我特别喜欢吃梨。")
        b = self.ui.command({"op": "new"})
        self.assertNotEqual(a["session"], b["session"])
        self.assertEqual(b["turn"], 0)
        self.send("这是另一个话题。")
        again = self.ui.command({"op": "switch", "target": a["session"]})
        self.assertEqual(again["messages"], a["messages"])
        c = self.send("你知道我喜欢吃什么吗？")
        self.assertEqual(c["messages"][-1]["evidence_turns"], [1])
        self.assertEqual(len(c["sessions"]), 2)
        ui = self.make()
        ui.command({"op": "switch", "target": a["session"]})
        self.assertEqual(ui.snapshot()["messages"], c["messages"])
        self.assertEqual(len(ui.agent.history), 2)

    def test_bad_requests_and_double_send(self):
        first = self.ui.snapshot()
        self.send("你好")
        for obj in [
            False,
            {"op": "bogus"},
            {"op": "send", "text": "  "},
            {"op": "switch", "target": "unavailable"},
            {"op": "send", "text": "a" * 4001},
        ]:
            with self.assertRaises(RequestError):
                self.ui.command(obj)
        with self.assertRaises(RequestError) as err:
            self.ui.command({"op": "send", "session": first["session"], "turn": 0, "text": "duplicate"})
        self.assertEqual(err.exception.status, 409)
        self.assertEqual(self.ui.agent.turn, 1)

    def test_in_flight_request_is_not_duplicated(self):
        allow = threading.Event()
        old = self.ui.agent.respond

        def blocked(text):
            allow.wait(3)
            return old(text)

        with patch.object(self.ui.agent, "respond", blocked):
            try:
                resp = self.ui.command({"op": "send", "text": "一轮", "session": self.ui.current, "turn": 0})
                self.assertEqual(resp["pending"], "一轮")
                self.assertEqual(self.ui.command({"op": "status"})["turn"], 0)
                with self.assertRaises(RequestError):
                    self.ui.command({"op": "new"})
            finally:
                allow.set()
            self.ui.job.result(timeout=5)
        self.assertEqual(self.ui.snapshot()["turn"], 1)

    def test_retry_and_stop(self):
        with (
            patch.object(self.ui.agent, "_generate_reply", side_effect=RuntimeError("取消")),
            patch("dawn.studio.traceback.print_exc"),
        ):
            snap = self.send("重试这句")
        self.assertTrue(snap["error"])
        self.assertEqual((snap["retry"], snap["turn"]), ("重试这句", 0))
        snap = self.send(snap["retry"])
        self.assertEqual((snap["turn"], snap["error"]), (1, ""))
        self.assertEqual(self.ui.command({"op": "stop"})["phase"], "closed")

    def test_frontend_ids_unique(self):
        import re

        ids = re.findall(r'\sid="([^"]+)"', HTML.read_text(encoding="utf-8"))
        self.assertEqual(len(ids), len(set(ids)))
        self.assertGreater(len(ids), 30)

    def test_unreadable_most_recent_session_does_not_hide_others(self):
        import os

        a = self.send("还能打开的记录。")
        folder = self.path / "aabbccddaabbccdd"
        folder.mkdir()
        p = folder / "memory.json"
        p.write_text("{", encoding="utf-8")
        os.utime(p, (1999999999, 1999999999))
        second = self.make()
        self.assertEqual(second.current, a["session"])
        self.assertIn("无法打开", second.snapshot()["error"])
        with self.assertRaises(RequestError):
            second.command(dict(op="switch", target=folder.name))
        self.assertEqual(second.current, a["session"])
        self.assertEqual(p.read_text(encoding="utf-8"), "{")

    def test_unchanged_conversation_bodies_are_not_read_on_each_turn(self):
        self.send("仅首轮标题需要读出。")
        self.ui.command({"op": "new"})
        self.send("第二段。")
        with patch.object(Path, "read_text", side_effect=AssertionError("重复读取旧会话")):
            snap = self.send("第二段的下一句。")
        self.assertEqual([x["count"] for x in snap["sessions"]], [2, 1])

    def test_one_rating_per_turn_never_enters_context(self):
        data = self.send("笨蛋，帮我做点事。")
        folder = self.path / data["session"]
        original = (folder / "memory.json").read_bytes()
        first = dict(
            op="rate", session=data["session"], previous=None, turn=1, question="compliance", answer="N"
        )
        snap = self.ui.command(first)
        expected = {"question": "compliance", "answer": "N"}
        self.assertEqual(snap["marks"], {"1": expected})
        self.assertEqual(snap["messages"], data["messages"])
        self.assertEqual((folder / "memory.json").read_bytes(), original)
        self.assertEqual(self.make().snapshot()["marks"], snap["marks"])
        stored = json.loads((folder / "ratings.json").read_text(encoding="utf-8"))
        self.assertEqual(stored, {"version": 1, "marks": {"1": expected}})
        self.assertNotIn("compliance", str(self.ui.agent.history))
        second = dict(first, previous=expected, question="answer", answer="?")
        after = self.ui.command(second)
        self.assertEqual(after["marks"], {"1": {"question": "answer", "answer": "?"}})
        self.assertEqual(self.ui.command({"op": "new"})["marks"], {})
        self.assertEqual(self.ui.command(dict(op="switch", target=data["session"]))["marks"], after["marks"])
        cleared = self.ui.command(dict(first, clear=True, previous=after["marks"]["1"]))
        self.assertEqual(cleared["marks"], {})
        self.assertEqual(cleared["turn"], 1)

    def test_stale_or_invalid_rating_does_not_change_other_turns(self):
        a = self.send("你好。")
        request = dict(op="rate", session=a["session"], turn=1, question="answer", answer="Y", previous=None)
        for changes in [
            dict(turn=0),
            dict(turn=2),
            dict(turn=True),
            dict(turn="1"),
            dict(session="old"),
            dict(answer=3),
            dict(question="unknown"),
            dict(answer=[]),
            dict(previous="N"),
        ]:
            with self.assertRaises(RequestError):
                self.ui.command({**request, **changes})
        self.assertEqual(self.ui.snapshot()["marks"], {})
        self.ui.command(request)
        with self.assertRaises(RequestError):
            self.ui.command(request)
        original = self.ui.snapshot()["marks"]
        with patch("dawn.studio.write_json", side_effect=OSError("模拟磁盘失败")):
            with self.assertRaises(RequestError):
                self.ui.command(dict(request, previous=original["1"], answer="N"))
        self.assertEqual(self.ui.snapshot()["marks"], original)

    def test_corrupt_ratings_do_not_block_chat_or_get_overwritten(self):
        a = self.send("还在吗？")
        path = self.path / a["session"] / "ratings.json"
        path.write_text("{", encoding="utf-8")
        self.ui = self.make()
        self.assertTrue(self.ui.snapshot()["mark_error"])
        self.assertEqual(self.send("继续聊天。")["turn"], 2)
        with self.assertRaises(RequestError):
            self.ui.command(
                dict(op="rate", session=a["session"], turn=1, question="answer", answer="Y", previous=None)
            )
        self.assertEqual(path.read_text(encoding="utf-8"), "{")
