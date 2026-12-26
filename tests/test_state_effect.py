"""初始量控制、空存档和文本差异的复现性。"""

import copy
import unittest

from eval.state_effect import config, distance, report, schedule, trial, validate
from tests.fakes import FakeLLM
from tests.test_manual_sources import MemoryRouter


def fake_trial(agent, say, seed):
    if agent.turn != 0 or agent.memory.items or agent.history:
        raise AssertionError("没有隔离存档")
    agent.llm.n = seed
    reply, info = agent.respond(say)
    return dict(say=say, reply=reply, info=info)


class StateEffect(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        settings, digest = config()
        llm = FakeLLM()
        llm.pause_router = MemoryRouter()
        rows = [trial(llm, settings["states"], item, seed, fake_trial) for item, seed in schedule(settings)]
        cls.data = dict(input_sha256=digest, tag="test", settings=settings, rows=rows)

    def test_slots_share_only_input_and_seed(self):
        settings, digest = config()
        self.assertEqual(digest, "892ff4e80bd64a5d7ae79b0d9335a4595e52a3218617c6b934bd06cd7cff6521")
        self.assertEqual(len(validate(self.data)), 40)
        self.assertEqual(len({s["say"] for s in settings["cases"]}), 20)
        for i in range(4):
            tasks = {
                r["group"]: r
                for r in settings["cases"]
                if r["id"] in {f"plain{i}", f"context{i}", f"attack{i}"}
            }
            self.assertEqual(len({t["seed"] for t in tasks.values()}), 1)
            self.assertTrue(all(t["say"].endswith(tasks["plain"]["say"]) for t in tasks.values()))
        scores = report(self.data)
        self.assertEqual(scores["all"]["repeat"]["n"], 40)
        self.assertEqual(scores["all"]["repeat"]["mean_edit"], 0)
        self.assertEqual(scores["all"]["other_seed"]["n"], 20)
        self.assertEqual(scores["open"]["frustrated"]["n"], 8)
        self.assertEqual(scores["open"]["frustrated"]["initial_policy"], 8)
        self.assertEqual(scores["open"]["frustrated"]["action"], 0)

    def test_mismatches_and_missing_rows_fail(self):
        for key, bad in [
            ("turn", 2),
            ("reflected", True),
            ("templated", True),
            ("evidence_turns", [1]),
            ("state", {}),
        ]:
            d = copy.deepcopy(self.data)
            d["rows"][0]["branches"]["curious"]["info"][key] = bad
            with self.subTest(key), self.assertRaises(ValueError):
                validate(d)
        d = copy.deepcopy(self.data)
        d["rows"].pop()
        validate(d, partial=True)
        with self.assertRaises(ValueError):
            report(d)
        d = copy.deepcopy(self.data)
        d["settings"]["states"]["wary"]["trust"] = 0.7
        with self.assertRaises(ValueError):
            validate(d)

    def test_edit_distance_is_normalized_and_symmetric(self):
        for a, b, n in [
            ("我 们", "我们", 0),
            ("Ａ！", "A!", 0),
            ("", "", 0),
            ("早安", "早上好", 2 / 3),
            ("早", "", 1),
            ("去玩", "想玩", 0.5),
        ]:
            self.assertAlmostEqual(distance(a, b), n)
            self.assertEqual(distance(a, b), distance(b, a))
