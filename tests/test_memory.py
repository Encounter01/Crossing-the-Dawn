"""记忆检索与落盘的单元测试（不需要模型）。"""
import os
import tempfile
import unittest

from dawn.memory import Memory


class MemoryTest(unittest.TestCase):
    """情景记忆。"""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.path = os.path.join(self.tmp.name, "m", "memory.json")
        self.mem = Memory(self.path)

    def tearDown(self):
        self.tmp.cleanup()

    def test_retrieves_relevant_memory(self):
        self.mem.add(1, "我叫小林，在做航天工程师", "很高兴认识你小林", 0.8, {})
        self.mem.add(2, "今天天气不错", "是啊", 0.1, {})
        self.mem.add(3, "我最喜欢的食物是火锅", "火锅很好吃", 0.5, {})
        got = self.mem.retrieve("你还记得我做什么工作吗，航天那个", now_turn=10, k=1)
        self.assertEqual(got[0]["turn"], 1)

    def test_unrelated_query_returns_nothing_weak(self):
        self.mem.add(1, "今天天气不错", "是啊", 0.0, {})
        self.assertEqual(self.mem.retrieve("qwertyuiop", now_turn=100, k=3), [])

    def test_exclude_last_skips_recent_items(self):
        self.mem.add(1, "我喜欢火锅", "好", 0.9, {})
        self.mem.add(2, "我喜欢火锅啊", "好", 0.9, {})
        got = self.mem.retrieve("火锅", now_turn=3, k=5, exclude_last=1)
        self.assertEqual([m["turn"] for m in got], [1])

    def test_persists_to_disk(self):
        self.mem.add(1, "我叫小林", "你好", 0.8, {"valence": 0.1})
        again = Memory(self.path)
        self.assertEqual(len(again.items), 1)
        self.assertEqual(again.items[0]["user"], "我叫小林")

    def test_importance_breaks_ties(self):
        self.mem.add(1, "苹果", "嗯", 0.1, {})
        self.mem.add(2, "苹果", "嗯", 0.9, {})
        got = self.mem.retrieve("苹果", now_turn=2, k=2)
        self.assertEqual(got[0]["turn"], 2)


if __name__ == "__main__":
    unittest.main()
