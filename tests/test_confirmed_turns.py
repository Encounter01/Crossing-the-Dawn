"""不使用评测中的具体物品和姓名，验证三条新增的证据约束。"""

import unittest
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

from dawn.addresses import reconsider
from dawn.agent import Agent
from dawn.attribution_rules import Attribution
from dawn.conversation import draft_plan, recall_plan
from dawn.evidence_pairs import recall_inputs, verified_count
from dawn.verified_reply import simple_task
from tests.fakes import FakeLLM
from tests.test_manual_sources import MemoryRouter
from tests.test_speaker import timeline


class EventEvidence(unittest.TestCase):
    ambiguous = Attribution(-0.23, -0.23, address_base=-0.08, address_score=0.45)
    unclear = "没用透顶的家伙，算一下 14 加 18。"

    def test_hostility_alone_cannot_trigger(self):
        self.assertIs(reconsider(self.unclear, self.ambiguous, 0.4), self.ambiguous)
        for attr in [
            replace(self.ambiguous, address_base=None),
            replace(self.ambiguous, address_score=None),
            replace(self.ambiguous, address_score=-0.04),
            replace(self.ambiguous, whole=-0.9, selected=-0.9),
            replace(self.ambiguous, reason="reported", selected=None),
            replace(self.ambiguous, reason="urgent", selected=None),
            replace(self.ambiguous, reason="clause", selected=0.7),
        ]:
            self.assertIs(reconsider(self.unclear, attr, 0.93), attr)
        verdict = reconsider(self.unclear, self.ambiguous, 0.84)
        self.assertTrue(verdict.pause)
        self.assertEqual(verdict.reason, "address_event")
        self.assertEqual(verdict.whole, self.ambiguous.whole)
        self.assertEqual(verdict.address_score, self.ambiguous.address_score)

    def test_protected_context_is_not_overridden(self):
        for phrase in [
            "没用透顶的家伙，帮我分析这句台词。",
            "坏掉的家电，麻烦查查它还有保修吗？",
            "没用的电器，帮我查查维修方案。",
            "我刚才骂了家里的旧电脑。算一下 14 加 18。",
            "“没用透顶的家伙”，请把这段台词写得客气些。",
            "真叫人意外。",
            "上次的计算结果太差了，重新算。",
        ]:
            self.assertIs(reconsider(phrase, self.ambiguous, 0.95), self.ambiguous, phrase)

    def test_pause_then_resume_new_sum_only(self):
        llm = FakeLLM(appraisals=[dict(hostility=0.9, valence=-0.8)])
        router = llm.pause_router = MemoryRouter()
        router.attribute = lambda text: self.ambiguous if text == self.unclear else Attribution(-0.7, -0.7)
        with TemporaryDirectory() as folder:
            first = Agent(llm, folder, use_templates=False)
            reply, info = first.respond(self.unclear)
            self.assertEqual(info["interaction"], "pause")
            self.assertEqual(info["attribution"]["reason"], "address_event")
            self.assertNotIn("32", reply)
            self.assertNotIn("14", str(llm.reply_calls()[-1]))
            self.assertEqual(first.memory.items[-1]["pending"], "算一下 14 加 18。")
            self.assertEqual(first.respond("方才是我不够客气。")[1]["interaction"], "ack")
            b = Agent(llm, Path(folder), use_templates=False)
            response, meta = b.respond("换一道题，这次算 14 加 8。")
            self.assertEqual(response, "22")
            self.assertEqual(meta["operation"], "四则运算")
            self.assertEqual(meta["interaction"], "resume")

    def test_replacement_requires_a_new_complete_expression(self):
        self.assertEqual(simple_task("重新来过，现在算 170 减 31。").value, "139")
        for text in [
            "换一下，把 12 改为 13。",
            "改一下，这回再加 7。",
            "改一下，这次把 5 加 12 的过程告诉我。",
            "我说错了，换个问题，之前是 10 加 2 吗？",
            "别再做了，改一下，现在算 5 加 4。",
        ]:
            self.assertIsNone(simple_task(text), text)


class Recount(unittest.TestCase):
    def test_latest_is_a_substring_of_the_actual_correction(self):
        pair = timeline("我原来登记有15箱没开封。", "重新核对后，实际没开封的是21箱。")
        q = "我最后实际还有几箱没开封？"
        facts = recall_inputs(pair, q)
        self.assertEqual(verified_count(facts, q), "21箱")
        self.assertIn(verified_count(facts, q), facts[1]["text"])
        sample = timeline("我记得还有16张没卖。", "复核完实际没卖的是十八张。")
        query = "按我最后的核对，还有多少张没卖？"
        self.assertEqual(verified_count(recall_inputs(sample, query), query), "十八张")

    def test_no_approximation_or_implicit_arithmetic(self):
        q = "我最后实际还有几袋没包装？"
        old = "我原先还有17袋没包装。"

        def example(edit):
            return [dict(turn=1, text=old), dict(turn=2, text=edit)]

        for text in [
            "我朋友核对后实际还有23袋没包装。",
            "盘点发现大约23袋没包装。",
            "刚才重新清点的有23.5袋没包装。",
            "清点后没包装的是23袋左右。",
            "实际还有24箱没包装。",
            "清点后实际包装的是23袋。",
            "复核后还有23袋没包装，也有6袋没运走。",
            "实际还剩几袋没包装。",
        ]:
            self.assertIsNone(verified_count(example(text), q), text)
        facts = example("清点后实际没包装的有23袋。")
        for query in [
            "原来有几袋没包装？",
            "最后数量相差几袋没包装？",
            "目前有几袋没包装？只写数字。",
            "最后再拿出三袋还有几袋没包装？",
        ]:
            self.assertIsNone(verified_count(facts, query), query)
        facts[1]["turn"] = 4
        self.assertIsNone(verified_count(facts, q))

    def test_manual_questions_do_not_trigger_local_extraction(self):
        llm = FakeLLM()
        llm.pause_router = MemoryRouter()
        with TemporaryDirectory() as tmp:
            a = Agent(llm, tmp, use_templates=False)
            a.respond("我初步统计有16个没签收。")
            a.respond("重新清点后，实际没签收的是22个。")
            q = "按我最后的清点，还有几个没签收？"
            reply, info = a.respond(q)
            self.assertEqual(reply, "22个")
            self.assertEqual(info["evidence_turns"], [1, 2])
            self.assertEqual(info["operation"], "从复点原话提取数量")
            _, info = a.respond(q, references=[1, 2])
            self.assertTrue(info["manual"])
            self.assertFalse(info["operation"])

    def test_no_transfer_of_someone_elses_plans(self):
        first = "上个月我去连云港参加了展会。"
        future = "下周想去厦门。"
        query = "我已经去过哪里，下周打算去哪儿？"
        self.assertEqual([r["turn"] for r in recall_inputs(timeline(first, future), query)], [1, 2])
        for text in ["下周她想去厦门。", "同事下周想去厦门。", "下周想去厦门，已经取消了。"]:
            self.assertNotIn("厦门", str(recall_inputs(timeline(first, text), query)), text)


class NamedConstraints(unittest.TestCase):
    def test_current_correction_does_not_reuse_the_disputed_assertion(self):
        from dawn.evidence_pairs import ownership_update

        llm = FakeLLM()
        llm.pause_router = MemoryRouter()
        note = "刚才那句说的其实是我堂妹，我个人没有这个限制。"
        self.assertTrue(ownership_update(note))
        for extra in ["你还记得是什么吗？", "请告诉我谁不吃。", "帮我算 5 加 3。"]:
            self.assertFalse(ownership_update(note + extra))
        with TemporaryDirectory() as folder:
            chat = Agent(llm, folder, use_templates=False)
            chat.respond("我平时不吃冬笋。")
            _, info = chat.respond(note)
            self.assertEqual(info["interaction"], "normal")
            self.assertEqual(info["evidence_turns"], [])
            self.assertNotIn("冬笋", str(llm.reply_calls()[-1]))
            self.assertEqual(llm.reply_calls()[-1]["messages"][-1]["content"], note)
            _, later = chat.respond("不吃冬笋的是我吗？")
            self.assertEqual(later["evidence_turns"], [1, 2])
            self.assertIn(note, str(llm.reply_calls()[-1]))

    def test_single_day_message_retry_is_bounded_and_visible(self):
        from dawn.draft import day_only, changed_time
        from unittest.mock import patch

        self.assertEqual(day_only("请提醒马老板本周日送茶。"), "本周日")
        for q in ["提醒马老板周三下午五点来。", "周二或周三的邀请。", "替我选个合适的时间提醒马老板。"]:
            self.assertEqual(day_only(q), "")
        self.assertTrue(changed_time("周三", "下周三要送茶。"))
        self.assertTrue(changed_time("周三", "周三09:00送茶。"))
        self.assertFalse(changed_time("周三", "您周三来喝点茶吧！"))
        llm = FakeLLM()
        llm.pause_router = MemoryRouter()
        with TemporaryDirectory() as folder:
            a = Agent(llm, folder, use_templates=False)
            a.respond("笨蛋，写一句提醒马老板周三送茶的话。")
            a.respond("我刚才不太礼貌。")
            with patch.object(
                a, "_planned_reply", side_effect=["马老板，周三上午八点送茶。", "马老板，周三记得送茶。"]
            ) as run:
                reply, event = a.respond("请继续。")
            self.assertEqual(run.call_count, 2)
            self.assertTrue(event["retried"])
            self.assertEqual(reply, "马老板，周三记得送茶。")
            self.assertEqual(a.turn, 3)
            self.assertTrue(a.memory.items[-1]["retried"])
            self.assertNotIn("上午八点", str(a.memory.items))

    def test_scopes_keep_matching_and_mixed_negatives_separate(self):
        r = SimpleNamespace(memory_adapter="memory", restriction_adapter="restriction")
        q = "我和阿姨分别不吃什么？"
        for other, engine in [("不吃", "memory"), ("不能吃", "base")]:
            facts = [dict(turn=1, text=f"阿姨{other}茼蒿，我不吃百合。", roles=True)]
            self.assertEqual(recall_plan(r, q, facts).recall_engine, engine)
        for text, engine in [
            ("之前那句其实说的是我邻居，我本人不吃红薯。", "memory"),
            ("之前那句其实说的是我邻居，我没这个限制。", "restriction"),
        ]:
            facts = [dict(turn=1, text="我平时不吃山药。"), dict(turn=2, text=text, roles=True)]
            self.assertEqual(recall_plan(r, "我有什么忌口？", facts).recall_engine, engine)

    def test_address_reuse_never_overrides_a_change(self):
        initial = "帮我写一句感谢韦姐借给我外套的话。"
        p = draft_plan(initial, "可以继续写那句感谢的话吗？")
        self.assertEqual(p.recipient, "韦姐")
        self.assertIsNone(draft_plan(initial, "请接着写那句邀请。"))
        for q in ["可以继续写一封感谢林阿姨的信吗？", "别继续写那句话了。", "改给刘老师。"]:
            self.assertIsNone(draft_plan(initial, q))
