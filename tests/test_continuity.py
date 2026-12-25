"""保存前后的最近对话、检索去重和失败回滚。"""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from dawn.agent import Agent
from dawn.memory import Memory
from tests.fakes import FakeLLM


class ContinuityTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.folder = Path(self.tmp.name) / "a"

    def start(self, **opts):
        return Agent(FakeLLM(), str(self.folder), use_templates=False, **opts)

    def test_last_instruction_survives_restart_without_duplicate(self):
        a = self.start()
        a.respond("预订的会议室叫云杉厅。")
        b = self.start()
        b.respond("预订的是哪间会议室？")
        messages = b.llm.reply_calls()[0]["messages"]
        self.assertEqual([m["role"] for m in messages], ["system", "user", "assistant", "user"])
        self.assertEqual(messages[1]["content"], "预订的会议室叫云杉厅。")
        self.assertNotIn("云杉厅", messages[0]["content"])

    def test_window_and_retrieval_are_disjoint(self):
        a = self.start(history_turns=3)
        for i in range(5):
            a.respond(f"第{i}个项目记录是松柏{i}")
        # 第三轮之前只有两条，不应再从长期检索里出现第一条。
        self.assertNotIn("松柏0", a.llm.reply_calls()[2]["messages"][0]["content"])
        b = self.start(history_turns=2)
        self.assertEqual(len(b.history), 2)
        self.assertEqual(b.history, a.history[-2:])
        b.respond("松柏0 的记录是什么？")
        system = b.llm.reply_calls()[0]["messages"][0]["content"]
        self.assertIn("松柏0", system)
        self.assertNotIn("松柏3", system)
        self.assertEqual(len(b.history), 2)

    def test_zero_window_does_not_expand_to_entire_history(self):
        a = self.start(history_turns=0, use_memory=False)
        for s in ("这是第一句", "这是第二句", "现在呢"):
            a.respond(s)
        self.assertEqual([len(c["messages"]) for c in a.llm.reply_calls()], [2, 2, 2])
        self.assertEqual(a.history, [])

    def test_disabling_retrieval_does_not_replay_old_session(self):
        self.start().respond("这是旧会话的细节。")
        b = self.start(use_memory=False)
        b.respond("这是新会话。")
        self.assertEqual(len(b.llm.reply_calls()[0]["messages"]), 2)
        b.respond("这是第二句。")
        self.assertEqual(len(b.llm.reply_calls()[1]["messages"]), 4)

    def test_state_retains_precision_and_old_saves_still_load(self):
        a = self.start()
        for i in range(4):
            a.respond(f"测试轮次 {i}")
        self.assertEqual(self.start().state, a.state)
        p = self.folder / "agent.json"
        old = {"turn": a.turn, "state": a.state.as_dict(), "self_model": a.self_model}
        p.write_text(json.dumps(old), encoding="utf-8")
        b = self.start()
        self.assertEqual(b.state.as_dict(), old["state"])
        self.assertEqual(b.history, a.history)

    def test_exclude_window_ceiling(self):
        mem = Memory(str(self.folder / "abc.json"))
        for i in range(2):
            mem.add(i + 1, "标记", "知道了", 1.0, {})
        for k in (2, 3, 4, 8):
            self.assertEqual(mem.retrieve("标记", 3, exclude_last=k), [])
        self.assertEqual(len(mem.retrieve("标记", 3, exclude_last=0)), 2)

    def test_failed_reply_does_not_advance_state_or_history(self):
        a = self.start()
        a.respond("第一轮。")
        before = vars(a.state).copy(), a.turn, list(a.history), list(a.memory.items)
        with patch.object(a, "_generate_reply", side_effect=RuntimeError("取消生成")):
            with self.assertRaises(RuntimeError):
                a.respond("这条不能写进去")
        self.assertEqual(before, (vars(a.state), a.turn, a.history, a.memory.items))
        a.respond("实际的下一轮")
        self.assertEqual(a.turn, 2)
        self.assertEqual([r["turn"] for r in a.memory.items], [1, 2])

    def test_interrupted_memory_write_does_not_damage_previous_file(self):
        a = self.start()
        a.respond("保留前一轮")
        p = self.folder / "memory.json"
        old = p.read_bytes()
        with patch("dawn.memory.os.replace", side_effect=OSError("目标不可用")):
            with self.assertRaises(OSError):
                a.respond("这轮写入失败")
        self.assertEqual(p.read_bytes(), old)
        self.assertEqual({p.name for p in self.folder.iterdir()}, {"agent.json", "memory.json"})
        self.assertEqual(self.start().turn, 1)

    def test_refuse_invalid_history_size(self):
        for opts in (dict(history_turns=-1), dict(reflect_every=0)):
            with self.assertRaises(ValueError):
                self.start(**opts)

    def test_power_interruption_after_memory_replacement(self):
        a = self.start(reflect_every=2)
        a.respond("保存第一轮。")
        previous = (self.folder / "agent.json").read_bytes()
        a.respond("第二轮需要反思。")
        (self.folder / "agent.json").write_bytes(previous)
        b = self.start()
        self.assertEqual(b.turn, 2)
        self.assertEqual(b.state, a.state)
        self.assertEqual(b.self_model, a.self_model)
        self.assertEqual(b.history, a.history)
        b.respond("继续。")
        self.assertEqual([r["turn"] for r in b.memory.items], [1, 2, 3])
        self.assertEqual(sum("checkpoint" in r for r in b.memory.items), 1)

    def test_interrupted_first_turn_does_not_create_duplicate_turn_one(self):
        a = self.start()
        a.respond("中断之前。")
        (self.folder / "agent.json").unlink()
        b = self.start()
        self.assertEqual(b.state, a.state)
        self.assertEqual(b.history, a.history)
        b.respond("中断之后。")
        self.assertEqual(b.turn, 2)
