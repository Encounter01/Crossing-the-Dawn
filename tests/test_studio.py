"""试聊存档、工作线程和容错，不接触真实个人存档。"""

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
