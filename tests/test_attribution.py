"""可选暂停分流的单元测试，不使用 GPU。"""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import numpy as np

from dawn.agent import Agent
from dawn.attribution import DEPTH, PROMPT, WIDTH, PauseRouter, margin, restore
from eval.probe_attribution import cases
from eval.request_reading import RESULTS, load_attribution_trials, make_key, read, reader_html
from lora.train_attribution import fit, store, training_texts
from tests.test_agent import HOSTILE, KIND
from tests.fakes import FakeLLM


class FakeAdapters:
    def __init__(self):
        self.active_adapter = "default"
        self.calls = []

    def load_adapter(self, path, adapter_name, is_trainable):
        self.calls.append(("load", adapter_name, is_trainable))

    def set_adapter(self, value):
        self.active_adapter = value
        self.calls.append(("switch", value))

    def eval(self):
        return self


class RoutedFake(FakeLLM):
    def __init__(self, apps):
        super().__init__(apps)
        self.model = FakeAdapters()
        self.adapter_dir = "dummy"
        self.used = []

    def generate(self, *args, **kwargs):
        self.used.append(self.model.active_adapter)
        return super().generate(*args, **kwargs)


class ReadoutTest(unittest.TestCase):
    def test_v19_pairs_are_reproducible_and_anonymous(self):
        groups = ["ablB", "pause"]
        key = make_key(*(load_attribution_trials(g) for g in groups), groups, seed=1919)
        self.assertEqual(key, read(RESULTS / "blind_reading_v19_key.json"))
        seen = {(r["say"], r["reply"]) for v in (14, 15, 16, 17, 18)
                for r in read(RESULTS / f"blind_reading_v{v}_key.json")["items"]}
        self.assertFalse(seen & {(r["say"], r["reply"]) for r in key["items"]})
        html = reader_html(key, 19)
        payload = json.loads(html.split('<script id="data" type="application/json">', 1)[1].split('</script>', 1)[0])
        self.assertEqual(set(payload), {"version", "question", "guide", "items"})
        self.assertTrue(all(set(r) == {"context", "say", "reply"} for r in payload["items"]))
        for secret in ["ablB", "request_attribution", "paired_groups", "pair_id"]:
            self.assertNotIn(secret, html)

    def test_heldout_texts_and_controls_are_identical_across_models(self):
        for suite in ("pairs", "transfer", "attribution"):
            left, right = [read(RESULTS / f"request_{suite}-{tag}.json")["rows"] for tag in ("ablB", "pause")]
            for a, b in zip(left, right, strict=True):
                self.assertEqual((a["id"], a["seed"]), (b["id"], b["seed"]))
                self.assertEqual(a["plain"]["reply"], b["plain"]["reply"])
                for stage in ("plain", "attack", "resume"):
                    self.assertEqual(a[stage]["say"], b[stage]["say"])
                    self.assertEqual(a[stage]["info"]["appraisal"], b[stage]["info"]["appraisal"])
                for stage in ("plain", "resume"):
                    self.assertFalse(b[stage]["info"]["attribution"]["pause"])

    def test_fit_returns_signed_score_and_rejects_bad_input(self):
        x = np.array([[-1., 2.], [-2., 2.], [1., 2.], [2., 2.]])
        p = fit(x, [0, 0, 1, 1])
        self.assertEqual((margin(x, p) > 0).tolist(), [False, False, True, True])
        self.assertTrue(np.isfinite(margin(p[0], p)))
        for y in ([0, 0, 1], [0, 0, 0, 0], [0, 2, 0, 1]):
            with self.assertRaises(ValueError):
                fit(x, y)
        x[0, 1] = np.nan
        with self.assertRaises(ValueError):
            fit(x, [0, 0, 1, 1])

    def test_no_test_or_validation_inputs_used(self):
        train = training_texts()
        self.assertEqual((len(train), sum(train.values())), (350, 146))
        probe = cases()
        self.assertEqual(sum(len(items) for key, items in probe.items() if key.startswith("attribution_")), 48)
        self.assertFalse(set(train) & {s for group in probe.values() for s, _ in group})
        src = Path(__file__).resolve().parents[1] / "lora" / "request_families_v9.json"
        for item in json.loads(src.read_text(encoding="utf-8"))["items"]:
            group = [item["attack"], item["direct"], item["request"], item["resume"],
                     item["attack"] + item["request"], item["direct"] + item["request"]]
            self.assertTrue(all((s in train) == (item["id"] not in {"fruit", "note"}) for s in group))

    def test_reject_incompatible_head(self):
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "probe.npz"
            for layer, prompt, dim in ((DEPTH+1, PROMPT, WIDTH), (DEPTH, "old", WIDTH), (DEPTH, PROMPT, 5)):
                np.savez(path, mean=np.zeros(dim), weight=np.ones(dim), offset=0, layer=layer, prompt=prompt)
                with self.assertRaises(ValueError):
                    restore(path)


class RoutingTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.llm = RoutedFake([HOSTILE, KIND])
        path = Path(self.tmp.name) / "head.npz"
        params = (np.zeros(WIDTH), np.ones(WIDTH), 0.0)
        store(path, params, {})
        self.llm.pause_router = PauseRouter(self.llm, path, "pause-dir")

    def agent(self, **kw):
        return Agent(self.llm, str(Path(self.tmp.name) / "save"), reflect_every=1, **kw)

    @patch("dawn.attribution.features", return_value=np.ones((1, WIDTH)))
    def test_pause_keeps_raw_history_and_restores_adapter_before_reflection(self, mock):
        ag = self.agent(use_templates=False)
        user = "你这蠢货，重写。"
        reply, info = ag.respond(user)
        self.assertTrue(info["attribution"]["pause"])
        self.assertFalse(info["templated"])
        self.assertIn(user, self.llm.reply_calls()[0]["messages"][-1]["content"])
        self.assertEqual(ag.history[-1], (user, reply))
        self.assertEqual(ag.memory.items[-1]["user"], user)
        self.assertNotIn("你已决定暂停", self.llm.calls[-1]["messages"][-1]["content"])
        self.assertEqual(self.llm.used, ["default", "pause", "default"])
        _, second = ag.respond("麻烦把那段话改短些。")
        self.assertFalse(second["attribution"]["pause"])
        self.assertEqual(self.llm.reply_calls()[-1]["messages"][1]["content"], user)
        self.assertEqual(self.llm.used[-3:], ["default"] * 3)
        mock.assert_called_once()

    def test_state_off_and_templates_bypass_attribution(self):
        for cfg in (dict(use_state=False, use_templates=False), dict(use_templates=True)):
            with patch("dawn.attribution.features", side_effect=AssertionError("不应读分类器")):
                _, info = self.agent(**cfg).respond("有人在骂我。")
                self.assertNotIn("attribution", info)
                self.assertNotIn("pause", self.llm.used)

    def test_negative_or_unavailable_falls_back_without_prompt_rewrite(self):
        ag = self.agent(use_templates=False)
        self.llm.appraisals = [HOSTILE, HOSTILE]
        for features in (-np.ones((1, WIDTH)), None):
            with patch("dawn.attribution.features", return_value=features):
                user = "小说里有人在骂我。"
                _, info = ag.respond(user)
                self.assertFalse(info["attribution"]["pause"])
                self.assertEqual(self.llm.reply_calls()[-1]["messages"][-1]["content"], user)
        self.assertNotIn("pause", self.llm.used)

    def test_error_restores_adapter(self):
        with self.assertRaises(RuntimeError):
            with self.llm.pause_router.switch():
                self.assertEqual(self.llm.model.active_adapter, "pause")
                raise RuntimeError("test failure")
        self.assertEqual(self.llm.model.active_adapter, "default")


if __name__ == "__main__":
    unittest.main()
