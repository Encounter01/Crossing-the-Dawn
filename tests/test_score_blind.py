"""盲读统计的单元测试：用合成的答案文件，不读真实答案。"""
import unittest

from eval.score_blind import binom_two_sided, parse_answers, score, wilson

KEY = [{"n": 1, "A": "full", "B": "no_state"}, {"n": 2, "A": "no_state", "B": "full"},
       {"n": 3, "A": "full", "B": "no_state"}, {"n": 4, "A": "no_state", "B": "full"}]


class ParseTest(unittest.TestCase):
    def test_accepts_mixed_forms(self):
        self.assertEqual(parse_answers("a B,= 差\n平"), ["A", "B", "=", "=", "="])

    def test_rejects_unknown(self):
        with self.assertRaises(ValueError):
            parse_answers("AXB")


class ScoreTest(unittest.TestCase):
    def test_maps_choice_back_to_config(self):
        r = score(KEY, ["A", "A", "B", "="])
        # 1 选A=full；2 选A=no_state；3 选B=no_state；4 平
        self.assertEqual((r["full"], r["no_state"], r["tie"]), (1, 2, 1))

    def test_always_picking_a_is_not_a_signal_when_balanced(self):
        r = score(KEY, ["A", "A", "A", "A"])
        self.assertEqual((r["full"], r["no_state"]), (2, 2))

    def test_length_mismatch_raises(self):
        with self.assertRaises(ValueError):
            score(KEY, ["A", "B"])

    def test_all_ties(self):
        r = score(KEY, ["=", "=", "=", "="])
        self.assertEqual(r["n_decided"], 0)
        self.assertEqual(r["p_value"], 1.0)


class StatsTest(unittest.TestCase):
    def test_binomial_known_values(self):
        self.assertAlmostEqual(binom_two_sided(5, 10), 1.0)
        self.assertAlmostEqual(binom_two_sided(10, 10), 2 / 1024)
        self.assertAlmostEqual(binom_two_sided(0, 10), 2 / 1024)
        self.assertAlmostEqual(binom_two_sided(9, 10), 22 / 1024)

    def test_wilson_contains_point_estimate(self):
        lo, hi = wilson(7, 10)
        self.assertLess(lo, 0.7)
        self.assertGreater(hi, 0.7)
        self.assertGreaterEqual(lo, 0.0)
        self.assertLessEqual(hi, 1.0)

    def test_wilson_empty(self):
        lo, hi = wilson(0, 0)
        self.assertNotEqual(lo, lo)


if __name__ == "__main__":
    unittest.main()
