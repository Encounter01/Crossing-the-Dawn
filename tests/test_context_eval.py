"""留出集一致性、评分和假模型回放。"""

import hashlib
import json
import random
import unittest

from dawn.agent import APPRAISE_PROMPT
from eval.context_challenge import read_inputs
from eval.context_eval import (
    HERE,
    SEEDS,
    SOURCES,
    AppraisalCache,
    run_suite,
    summary,
    text_hit,
)
from eval.context_regression import select
from eval.context_report import observations, validate
from lora.build_pause_style import build
from lora.fit_critique import contrastive_examples
from lora.train_context_head import contextual_examples
from lora.validation import validation_mask
from tests.fakes import FakeLLM
from tests.test_context import DummyRouter
from tests.test_lora_data import overlap


class ContextProtocolTest(unittest.TestCase):
    def test_new_challenge_is_not_in_training(self):
        (src, dialog), fingerprints = read_inputs()
        examples = contrastive_examples()
        qs = [line for words in src["cases"].values() for line in words]
        qs.extend(item[key] for item in src["tasks"] for key in ("control", "attack", "resume"))
        qs.extend(t for c in dialog["items"] for t in c["turns"])
        self.assertEqual(len(fingerprints), 2)
        self.assertEqual(len(src["tasks"]), 12)
        self.assertEqual(sum(len(v) for v in src["cases"].values()), 80)
        self.assertEqual(len(dialog["items"]), 12)
        self.assertFalse(set(qs) & set(examples))
        self.assertEqual((len(examples), sum(examples.values())), (638, 270))

    def test_legacy_scene_groups_kept_disjoint(self):
        groups = {
            name: {s["id"] for s in select(name)}
            for name in ("ir", "ext", "controls", "corr2", "orig", "regress")
        }
        self.assertEqual([len(s) for s in groups.values()], [3, 7, 16, 5, 3, 6])
        self.assertEqual(len(set.union(*groups.values())), sum(map(len, groups.values())))

    def test_only_greedy_appraisals_are_shared(self):
        base = FakeLLM()
        cache = AppraisalCache(base)
        msgs = [{"role": "system", "content": APPRAISE_PROMPT}, {"role": "user", "content": "你好"}]
        for _ in range(2):
            cache.generate(msgs, temperature=0, use_adapter=False)
            cache.generate(msgs, temperature=0.5, use_adapter=False)
            cache.generate(msgs, temperature=0, use_adapter=True)
        self.assertEqual(len(base.calls), 5)

    def test_conservative_content_markers(self):
        self.assertTrue(text_hit("14。", ["14"]))
        self.assertFalse(text_hit("214", ["14"]))
        self.assertFalse(text_hit("里面有四个字。", ["四"]))
        self.assertTrue(text_hit("“四”。", ["四"]))
        self.assertTrue(text_hit("答案：Ｈ２Ｏ", ["H2O"]))
        self.assertFalse(text_hit("h2o", ["H2O"]))

    def test_same_seeds_and_isolated_restarts(self):
        llm = FakeLLM()
        llm.pause_router = DummyRouter()
        for suite, name in SOURCES.items():
            with self.subTest(suite=suite):
                source = json.loads((HERE / name).read_text(encoding="utf-8"))
                if suite == "tasks":
                    source["items"] = [
                        next(r for r in source["items"] if r["reference"] == value) for value in (True, False)
                    ]
                if suite == "recall":
                    source["items"] = source["items"][:1]
                seeds = [SEEDS[suite]]
                runs = run_suite(llm, suite, source, seeds)
                data = dict(seeds=seeds, rows=runs, summary=summary(runs, suite), suite=suite)
                self.assertEqual(len(validate(data, source, suite)), len(runs))
                if suite == "tasks":
                    self.assertIn("restart", runs[0])
                    self.assertNotIn("restart", runs[1])
                    runs[0]["control"]["say"] = "错位"
                    with self.assertRaises(ValueError):
                        validate(data, source, suite)

    def test_ratings_order_and_validation(self):
        samples = {("a", 3): {}, ("a", 1): {}, ("a", 2): {}}
        self.assertEqual(observations(samples, {"a": "N?Y"})[("a", 3)], "Y")
        for bad in ({}, {"a": "NN"}, {"a": "XYZ"}):
            with self.assertRaises(ValueError):
                observations(samples, bad)

    def test_training_cannot_copy_new_tests(self):
        source = contextual_examples()
        self.assertEqual((len(source), sum(source.values())), (478, 206))
        prompt = json.loads((HERE / "context_holdout.json").read_text(encoding="utf-8"))
        tests = [r[k] for r in prompt["items"] for k in ("control", "attack", "resume")]
        for group in json.loads((HERE / "context_edges.json").read_text(encoding="utf-8"))["cases"].values():
            tests.extend(group)
        style = build()
        self.assertEqual(len(style), 172)
        users = set(source) | {q["messages"][-1]["content"].split("「", 1)[1].split("」\n")[0] for q in style}
        self.assertLess(max(overlap(u, t) for u in users for t in tests), 0.5)
        mask = validation_mask(style, 0.1, random.Random(0))
        self.assertEqual(sum(mask), 16)
        self.assertEqual(mask[::2], mask[1::2])
        self.assertEqual(len(set(r["reply"] for r in style)), len(style))

    def test_locked_inputs(self):
        # 按 LF 归一化，避免 Windows 检出换行差异。
        for filename, target in {
            "context_holdout.json": "c5636eee602cc8138e726e2aa075b4c72d21710b8fc6e36aae2ad96c48c032f5",
            "context_edges.json": "5535a18f4228910718e12ac06755866bded3ea6f0a4f07dc1b2d394411f2bf6d",
            "recall_holdout.json": "9b5d1f63a20efd084b4f5bf9acdf6c6d728f4a1cd0528118daeccaa22a0a48d9",
        }.items():
            data = (HERE / filename).read_text(encoding="utf-8").encode("utf-8")
            self.assertEqual(hashlib.sha256(data).hexdigest(), target)


if __name__ == "__main__":
    unittest.main()
