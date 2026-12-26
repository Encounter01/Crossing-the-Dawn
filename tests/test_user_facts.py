"""只核对证据选择、调用范围与适配器切回。无需 GPU。"""

import unittest
from tempfile import TemporaryDirectory
from unittest.mock import patch

from dawn.agent import Agent
from dawn.attribution import ContextRouter
from dawn.user_facts import select, memory_route
from tests.fakes import FakeLLM
from tests.test_attribution import FakeAdapters
from tests.test_manual_sources import MemoryRouter
from tests.test_speaker import timeline


class EvidenceTests(unittest.TestCase):
    def test_activity_can_have_an_omitted_subject(self):
        rows = timeline("我以前喜欢搜集各地的车票。", "最近改为搜集邮戳了。")
        q = "我以前和现在的收藏是什么？"
        facts = select(rows, q)
        self.assertEqual([x["turn"] for x in facts], [1, 2])
        self.assertTrue(memory_route(q, facts))
        self.assertIn("邮戳", facts[1]["text"])

    def test_implicit_subject_must_have_an_owner(self):
        rows = timeline("我的同桌喜欢收集钢笔。", "后来换成收集橡皮。")
        self.assertNotIn("橡皮", str(select(rows, "我的收藏爱好有变化吗？")))
        rows = timeline("我上周收集了几张卡片。", "今天太阳很亮。", "最近改为收集树叶了。")
        self.assertNotIn("树叶", str(select(rows, "我现在在收集什么？")))

    def test_preferences_can_start_with_an_object(self):
        rows = timeline("果汁我每次都选常温的，不加果粒。", "我的同事很喜欢加果粒。")
        q = "按我的习惯给柜台说一句点果汁的话。"
        found = select(rows, q)
        self.assertEqual([i["turn"] for i in found], [1])
        self.assertIn("常温", found[0]["text"])
        self.assertTrue(memory_route(q, found))

    def test_temporal_pair_survives_newer_position(self):
        rows = timeline("我以前在镇江开了一家装裱店。", "我转行了，现在在太原做质检。")
        facts = select(rows, "你记得我在镇江做什么吗？现在呢？")
        self.assertEqual([x["turn"] for x in facts], [1, 2])

    def test_different_party_is_visible_only_for_an_attribution_question(self):
        rows = timeline("合租的伙伴每晚会练琴，我更喜欢散步。", "我们都睡得很早。")
        pair = select(rows, "我俩中经常练琴的人是谁？")
        self.assertIn("伙伴", str(pair))
        self.assertTrue(any(r.get("roles") for r in pair))
        self.assertEqual(select(rows, "请说说月食是怎么形成的？"), [])

    def test_do_not_take_hypotheses_or_other_prompts_as_facts(self):
        rows = timeline(
            "如果我之前在济宁开过一家店。", "假如我想搬到南方。", "我从前喜欢攀岩。", "现在改为练田径。"
        )
        rows[-1]["interaction"] = "cancel"
        for q in ["我从前和现在的工作各是什么？", "我的爱好是什么？"]:
            facts = select(rows, q)
            self.assertNotIn("田径", str(facts))
            self.assertNotIn("济宁", str(facts))
            self.assertNotIn("南方", str(facts))
        self.assertEqual(select(rows, "我的爱好是什么？", limit=0), [])

    def test_retry_and_reference_selection_do_not_mutate_source(self):
        rows = timeline("我以前在宜昌做成衣。", "我现在住在晋城。")
        before = [dict(r) for r in rows]
        select(rows, "我现在和以前分别在哪？")
        self.assertEqual(rows, before)


class AdapterTest(unittest.TestCase):
    def test_actual_adapter_router_restores_the_active_one(self):
        import types

        model = FakeAdapters()
        with patch("dawn.attribution.restore", return_value=()):
            r = ContextRouter(
                types.SimpleNamespace(adapter_dir="main", model=model), "head", "first", "repeat"
            )
        r.attach_recall("memory-dir")
        self.assertEqual(model.active_adapter, "default")
        self.assertEqual(r.memory_adapter, "memory")
        self.assertIn(("load", "memory", False), model.calls)
        with self.assertRaises(RuntimeError):
            with r.switch(r.memory_adapter):
                self.assertEqual(model.active_adapter, "memory")
                raise RuntimeError("模拟错误")
        self.assertEqual(model.active_adapter, "default")
        with self.assertRaises(ValueError):
            r.attach_recall("memory-dir")

    def test_automatic_source_and_manual_flag(self):
        llm = FakeLLM()
        llm.pause_router = MemoryRouter()
        with TemporaryDirectory() as path:
            agent = Agent(llm, path, use_templates=False)
            agent.respond("我喜欢喝花茶，同学爱喝可可。")
            agent.respond("我们常一起去咖啡馆。")
            _, event = agent.respond("我和同学中，谁喜欢喝可可？")
            self.assertEqual(event["interaction"], "recall")
            self.assertFalse(event["manual"])
            self.assertTrue(event["evidence_turns"])
            self.assertEqual(event["recall_engine"], "memory")
            self.assertEqual(llm.pause_router.active_name, "main")
            self.assertNotIn("回复1", str(llm.reply_calls()[-1]["messages"]))

    def test_base_remains_available_without_adapter(self):
        llm = FakeLLM()
        llm.pause_router = MemoryRouter()
        llm.pause_router.memory_adapter = None
        with TemporaryDirectory() as path:
            a = Agent(llm, path, use_templates=False)
            a.respond("我不爱吃芒果。")
            _, r = a.respond("我有什么忌口？")
            self.assertEqual(r["recall_engine"], "base")
            self.assertFalse(llm.pause_router.calls)
