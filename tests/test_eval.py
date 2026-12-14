"""评测框架与汇总统计的单元测试（不需要模型）。"""
import unittest

from eval.run_eval import run_check, run_scenario, CONFIGS
from eval.summarize import bootstrap_ci, summarize, trial_rate
from tests.fakes import FakeLLM


def fake_run(id_, passes, repeat=0, family="f", split="tuned"):
    """构造一个只含检查结果的运行记录。"""
    return {"id": id_, "repeat": repeat, "family": family, "split": split,
            "checks": [{"pass": p} for p in passes]}


class SummarizeTest(unittest.TestCase):
    """汇总统计。"""

    def test_trial_rate(self):
        self.assertAlmostEqual(trial_rate(fake_run("a", [True, False, True, True])), 0.75)

    def test_paired_difference_sign_and_mean(self):
        results = {
            "full": [fake_run("a", [True, True], r) for r in range(5)],
            "no_state": [fake_run("a", [True, False], r) for r in range(5)],
        }
        s = summarize(results)
        d = s["paired"]["no_state"]["all"]
        self.assertAlmostEqual(d["mean"], 0.5)
        self.assertEqual(d["n"], 5)
        self.assertGreater(d["ci"][0], 0)  # 每次差都是 0.5，区间必然在 0 之上

    def test_ci_contains_zero_when_no_effect(self):
        diffs = [0.5, -0.5, 0.5, -0.5, 0.0, 0.0, 0.5, -0.5]
        lo, hi = bootstrap_ci(diffs)
        self.assertLessEqual(lo, 0.0)
        self.assertGreaterEqual(hi, 0.0)

    def test_ci_needs_two_values(self):
        lo, hi = bootstrap_ci([0.3])
        self.assertNotEqual(lo, lo)  # nan

    def test_ci_is_reproducible(self):
        d = [0.1, 0.3, -0.2, 0.4, 0.0]
        self.assertEqual(bootstrap_ci(d), bootstrap_ci(d))

    def test_splits_and_families_are_separated(self):
        results = {"full": [
            fake_run("a", [True], 0, family="x", split="tuned"),
            fake_run("b", [False], 0, family="x", split="heldout"),
        ]}
        g = summarize(results)["by_config"]["full"]
        self.assertEqual(g["split:tuned"]["mean"], 1.0)
        self.assertEqual(g["split:heldout"]["mean"], 0.0)
        self.assertEqual(g["family:x"]["n"], 2)

    def test_pairs_match_on_scenario_and_repeat(self):
        results = {
            "full": [fake_run("a", [True, True], 0), fake_run("a", [False, False], 1)],
            "none": [fake_run("a", [True, True], 0), fake_run("a", [True, True], 1)],
        }
        d = summarize(results)["paired"]["none"]["all"]
        self.assertAlmostEqual(d["mean"], -0.5)  # 重复 0 差 0，重复 1 差 -1


class RunScenarioTest(unittest.TestCase):
    """run_scenario 的行为。"""

    SC = {"id": "s", "family": "fam", "split": "heldout",
          "turns": [{"say": "你好"}, {"say": "再见"}],
          "checks": [{"after": 2, "type": "state_lt", "dim": "frustration", "value": 0.9}]}

    def test_records_family_split_and_seed(self):
        res = run_scenario(FakeLLM(), self.SC, CONFIGS["full"], sample=False, seed=7)
        self.assertEqual((res["family"], res["split"], res["seed"]), ("fam", "heldout", 7))
        self.assertTrue(res["checks"][0]["pass"])
        self.assertEqual(len(res["log"]), 2)

    def test_greedy_forces_temperature_zero_and_restores(self):
        llm = FakeLLM()
        original = llm.generate
        run_scenario(llm, self.SC, CONFIGS["full"], sample=False)
        self.assertTrue(all(c["temperature"] == 0 for c in llm.calls))
        self.assertEqual(llm.generate, original)

    def test_sampling_keeps_policy_temperature(self):
        llm = FakeLLM()
        run_scenario(llm, self.SC, CONFIGS["full"], sample=True)
        self.assertTrue(any(c["temperature"] > 0 for c in llm.reply_calls()))

    def test_unknown_check_type_raises(self):
        with self.assertRaises(ValueError):
            run_check({"type": "nope", "after": 1}, [{"reply": "", "info": {}}], None, "")


if __name__ == "__main__":
    unittest.main()
