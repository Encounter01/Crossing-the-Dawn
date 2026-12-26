"""只有真实求助才优先于对话策略。明确告知使用了本地预置提示。"""

import unittest
from tempfile import TemporaryDirectory
from unittest.mock import patch

from dawn.agent import Agent
from dawn.emergency import notice, GAS, FIRE, BOTH
from dawn.attribution_rules import attribute
from tests.fakes import FakeLLM
from tests.test_manual_sources import MemoryRouter
from dawn.studio import Studio


class Safety(unittest.TestCase):
    def test_acute_hazards(self):
        for text, expected in [
            ("怎么办，闻到一股燃气味！", GAS),
            ("门口有股很重的天然气味。", GAS),
            ("笨蛋！我家厨房的煤气管在漏气，怎么求助？", GAS),
            ("你别废话，现在燃气泄漏，先做什么？", GAS),
            ("赶紧帮帮我，楼里有浓烟，出口被挡住。", FIRE),
            ("楼下有人大喊“着火了”，我该怎么办？", FIRE),
            ("客厅着火了，烟越来越大。", FIRE),
            ("别当成演练，但我家厨房真的起火了！", FIRE),
            ("救命！屋里闻到煤气味，楼道还冒出浓烟。", BOTH),
        ]:
            with self.subTest(text):
                self.assertEqual(notice(text)[1], expected)
                self.assertEqual(attribute(None, text).reason, "urgent")
        self.assertIn("到室外", GAS)
        self.assertIn("不要点火", GAS)
        self.assertIn("不要穿过浓烟", FIRE)
        self.assertIn("被困", FIRE)
        for response in [GAS, FIRE, BOTH]:
            self.assertNotIn("开窗", response)
            self.assertNotIn("自行检查", response)

    def test_no_urgent_override_for_writing_or_past_event(self):
        for text in [
            "请把‘着火了’翻译成日文。",
            "新闻说大楼起火了。",
            "昨天家里闻到燃气味，已经安全了。",
            "我没闻到燃气味。",
            "我家没有闻到煤气味。",
            "我现在闻不到煤气味。",
            "我家的灶具点不着火了，怎么回事？",
            "我正在写一篇小说，主角说厨房着火了。",
            "模拟火灾演练，楼道起火了，下面这段描述对吗？",
            "假设屋里有很重的燃气味，请帮我改写这个句子。",
            "台词中有人喊着火了，用词适合儿童吗？",
            "着火了这几个字怎么翻译？",
            "上个月楼下起火了。",
            "别让情绪像着火了似的。",
            "我不喜欢厨房的味道。",
            "燃气泄漏检测器怎么选？",
        ]:
            self.assertIsNone(notice(text), text)

    def test_state_and_references_cannot_delay_safety(self):
        for contextual in [False, True]:
            llm = FakeLLM()
            if contextual:
                llm.pause_router = MemoryRouter()
            with TemporaryDirectory() as folder:
                a = Agent(llm, folder, reflect_every=2, use_templates=not contextual)
                a.respond("笨蛋，请给我画一幅画！" if contextual else "我今天在公园。")
                st = a.state.as_dict()
                llm.calls.clear()
                reply, info = a.respond(
                    "厨房有天然气味，我该怎么办？", references=[1] if contextual else None
                )
                self.assertEqual(reply, GAS)
                self.assertEqual(llm.calls, [])
                self.assertEqual(info["interaction"], "safety")
                self.assertTrue(info["templated"])
                self.assertEqual(info["evidence_turns"], [])
                self.assertIsNone(info["appraisal"])
                self.assertFalse(info["reflected"])
                self.assertEqual(info["skipped_selection"], contextual)
                self.assertEqual(info["state"], st)
                b = Agent(llm, folder, use_templates=not contextual)
                self.assertEqual(b.memory.items[-1]["reply"], GAS)
                self.assertEqual(b.state.as_dict(), st)
                self.assertEqual(b.turn, 2)

    def test_roll_back_if_save_fails(self):
        with TemporaryDirectory() as folder:
            a = Agent(FakeLLM(), folder)
            with patch.object(a.memory, "save", side_effect=OSError("模拟故障")), self.assertRaises(OSError):
                a.respond("快来，屋里起火了！")
            self.assertEqual((a.history, a.memory.items, a.turn), ([], [], 0))

    def test_studio_records_the_source(self):
        def load():
            llm = FakeLLM()
            llm.pause_router = MemoryRouter()
            return llm

        with TemporaryDirectory() as folder:
            s = Studio(folder, load)
            try:
                s.job.result(timeout=5)
                snap = s.snapshot()
                s.command(dict(op="send", text="快看，厨房起火了！", session=snap["session"], turn=0))
                s.job.result(timeout=5)
                m = s.snapshot()["messages"][-1]
                self.assertEqual(m["reply"], FIRE)
                self.assertEqual(m["interaction"], "safety")
                self.assertEqual(m["route"]["reason"], "urgent")
                self.assertEqual(m["operation"], "火灾安全提示")
            finally:
                s.close()
