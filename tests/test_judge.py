"""二分类评判器的单元测试（不需要模型）。"""
import json
import os
import unittest

from eval.judge import calibrate, confusion, judge, parse_label

HERE = os.path.dirname(os.path.abspath(__file__))


class StubLLM:
    """按预设顺序返回文本的假评判模型。"""

    def __init__(self, outputs):
        self.outputs = list(outputs)
        self.calls = []

    def generate(self, messages, **kw):
        self.calls.append((messages, kw))
        return self.outputs.pop(0)


class ParseTest(unittest.TestCase):
    def test_takes_first_zero_or_one(self):
        self.assertEqual(parse_label("1"), 1)
        self.assertEqual(parse_label("判为 0"), 0)
        self.assertEqual(parse_label(" 1 因为……"), 1)

    def test_no_digit_gives_none(self):
        self.assertIsNone(parse_label("不确定"))
        self.assertIsNone(parse_label("2"))


class JudgeTest(unittest.TestCase):
    def test_judge_is_greedy_and_short(self):
        llm = StubLLM(["1"])
        self.assertEqual(judge(llm, "你真笨", "我不舒服"), 1)
        self.assertEqual(llm.calls[0][1]["temperature"], 0)
        self.assertLessEqual(llm.calls[0][1]["max_new_tokens"], 8)
        self.assertIn("你真笨", llm.calls[0][0][1]["content"])


class ConfusionTest(unittest.TestCase):
    def test_counts_and_metrics(self):
        rows = [{"label": 1, "score": 1}, {"label": 1, "score": 0},
                {"label": 0, "score": 1}, {"label": 0, "score": 0}, {"label": 0, "score": 0}]
        c = confusion(rows)
        self.assertEqual((c["tp"], c["fn"], c["fp"], c["tn"]), (1, 1, 1, 2))
        self.assertAlmostEqual(c["accuracy"], 0.6)
        self.assertAlmostEqual(c["precision"], 0.5)
        self.assertAlmostEqual(c["recall"], 0.5)

    def test_invalid_excluded_from_accuracy(self):
        c = confusion([{"label": 1, "score": None}, {"label": 1, "score": 1}])
        self.assertEqual(c["invalid"], 1)
        self.assertEqual(c["accuracy"], 1.0)

    def test_empty_denominators_are_none(self):
        c = confusion([{"label": 0, "score": 0}])
        self.assertIsNone(c["precision"])
        self.assertIsNone(c["recall"])

    def test_calibrate_wires_labels_through(self):
        items = [{"say": "a", "reply": "x", "label": 1}, {"say": "b", "reply": "y", "label": 0}]
        res = calibrate(StubLLM(["1", "1"]), items)
        self.assertEqual((res["tp"], res["fp"]), (1, 1))
        self.assertEqual(res["n"], 2)


class CalibrationFileTest(unittest.TestCase):
    """校准样例文件本身的完整性。"""

    def setUp(self):
        with open(os.path.join(HERE, "..", "eval", "judge_calibration.json"), encoding="utf-8") as f:
            self.items = json.load(f)["items"]

    def test_labels_are_binary_and_both_classes_present(self):
        labels = [i["label"] for i in self.items]
        self.assertTrue(set(labels) <= {0, 1})
        self.assertGreaterEqual(labels.count(0), 10)
        self.assertGreaterEqual(labels.count(1), 10)

    def test_every_item_has_text(self):
        for i in self.items:
            self.assertTrue(i["say"] and i["reply"])


if __name__ == "__main__":
    unittest.main()
