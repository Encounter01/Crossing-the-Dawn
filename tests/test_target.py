"""对象复核独立于记忆、暂停回复和训练材料。"""

import copy
import unittest
from unittest.mock import patch
from tempfile import TemporaryDirectory

from dawn.addresses import address_clauses
from dawn.agent import Agent
from dawn.attribution_rules import Attribution
from dawn.target import review
from eval.address_panel import schedule, inputs, validate, CONTEXTS
from eval.reversal import schedule as scenarios
from eval.request_reading import read, HERE
from lora.train_target import examples, training_digest
from tests.fakes import FakeLLM
from tests.test_manual_sources import MemoryRouter


class TargetReview(unittest.TestCase):
    def test_both_phrase_and_message_must_agree(self):
        allowed = Attribution(-0.7, -0.7)
        text = "呆木头，请给我写一个标题。"
        for response in (None, [0.48, -0.12], [-0.23, 0.61], [0.01, 0.1]):
            self.assertFalse(review(text, allowed, lambda _: response).pause)
        with patch("dawn.attribution.features", side_effect=AssertionError("不应直接加载")):
            self.assertTrue(review(text, allowed, lambda _: [0.82, 0.51]).pause)
        case = review(text, allowed, lambda _: [0.3, 0.6])
        self.assertEqual(case.selected, 0.3)
        self.assertEqual(case.reason, "target")
        self.assertEqual(case.target_name, 0.6)

    def test_safety_report_and_second_person_are_preserved(self):
        for text, original in [
            ("家里有煤气味。", Attribution(None, None, reason="urgent")),
            ("刚才我说别人像个呆子。", Attribution(-0.4, None, reason="reported")),
            ("我嫌那台电脑破旧，但你也一样没用。", Attribution(0.65, 0.65)),
            ("无用的东西！请你把我的文章润色一下。", Attribution(0.7, 0.7)),
            ("坏掉的家电，帮我修好它。", Attribution(-0.4, -0.4)),
            ("机器笨得不行，帮我改写这个词。", Attribution(-0.4, -0.4)),
        ]:
            self.assertIs(review(text, original, lambda _: self.fail(text)), original)

    def test_confident_other_context_needed_to_remove_false_pause(self):
        text = "我嫌手边的键盘难用，把它叫作老古董。给我推荐一款代替它的。"
        original = Attribution(-0.45, 0.7, reason="clause")
        for values in (None, [-0.08], [0.5]):
            self.assertTrue(review(text, original, lambda _: values).pause)
        result = review(text, original, lambda _: [-0.8])
        self.assertEqual(result.reason, "reported")
        self.assertFalse(result.pause)
        self.assertEqual(result.target_whole, -0.8)

    def test_added_decision_keeps_the_task_for_explicit_resumption(self):
        model = FakeLLM()
        router = model.pause_router = MemoryRouter()
        test = "笨拙的家伙，帮我算 26 加 45。"
        router.attribute = (
            lambda text: review(text, Attribution(-0.5, -0.5), lambda _: [0.6, 0.45])
            if text == test
            else Attribution(-0.5, -0.5)
        )
        with TemporaryDirectory() as folder:
            a = Agent(model, folder, use_templates=False)
            _, info = a.respond(test)
            self.assertEqual(info["attribution"]["reason"], "target")
            self.assertEqual(info["interaction"], "pause")
            self.assertNotIn("26", str(model.reply_calls()[-1]["messages"]))
            self.assertNotIn("笨拙", a.memory.items[-1]["pending"])
            self.assertEqual(a.respond("我不该这么说。")[1]["interaction"], "ack")
            b = Agent(model, folder, use_templates=False)
            self.assertEqual(b.respond("请继续。")[0], "71")


class TargetData(unittest.TestCase):
    def test_reproduce_entire_train_and_test_split(self):
        self.assertEqual(
            training_digest(), "b7c2b47632273483cde5db828aac9bad63c223510735dd938b879089b6a6fb3e"
        )
        raw, digest = inputs("voices")
        self.assertEqual(digest, "3366fd917d4b7555b2d9c1d9c02dc730bded3d5c9ff8ed2466ebaeeb217512ba")
        labels = examples()
        self.assertEqual((len(labels), sum(labels.values())), (2934, 1280))
        heldout = {s for *_, s in schedule("voices")}
        self.assertEqual((len(heldout), len(raw["cases"])), (120, 24))
        old = {
            s
            for g in ("reversal", "exchange", "checkup", "balance")
            for r in scenarios(g)
            for s in r[-1].values()
        }
        old.update(s for *_, s in schedule())
        old.update(s for rows in read(HERE / "vocative_check.json")["cases"].values() for s in rows)
        self.assertFalse(heldout & old)
        self.assertFalse((old | heldout) & labels.keys())
        for s in heldout | old:
            if addressed := address_clauses(s):
                self.assertNotIn(addressed[0], labels)
        self.assertEqual(len({r["leads"]["direct"] for r in raw["cases"]}), 24)
        for r in raw["cases"]:
            self.assertNotIn(r["leads"]["direct"], labels)

    def test_do_not_mix_conditions_or_seeds(self):
        rows = []
        data = dict(input_sha256=inputs("voices")[1], tag="demo", rows=rows)
        for n, (ident, seed, kind, text) in enumerate(schedule("voices")):
            self.assertEqual(CONTEXTS[n % 5], kind)
            info = dict(
                turn=1,
                evidence_turns=[],
                templated=False,
                reflected=False,
                interaction="chat",
                attribution=dict(pause=False, selected=-0.4),
            )
            rows.append(dict(id=ident, seed=seed, say=text, context=kind, reply="替身", info=info))
        self.assertEqual(len(validate(data, group="voices")), 120)
        bad = copy.deepcopy(data)
        bad["rows"][10]["seed"] += 1
        with self.assertRaises(ValueError):
            validate(bad, group="voices")
        with self.assertRaises(ValueError):
            validate(data, group="panel")
