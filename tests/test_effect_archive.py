"""在不加载模型的情况下复算每次状态更新、分支变化和原文复核分母。"""

import copy
import json
import unittest

from eval.request_reading import read, RESULTS
from eval.state_effect import report, validate
from eval.state_report import build, outcome, render


class ArchivedEffects(unittest.TestCase):
    def test_recalculate_all_branches(self):
        data = read(RESULTS / "state-steady.json")
        rows = validate(data)
        self.assertEqual(len(rows), 40)
        self.assertEqual(sum(len(r["branches"]) for r in rows), 200)
        summary = report(data)
        self.assertEqual(data["summary"], summary)
        for field in ("changed", "mode", "action", "initial_policy", "mean_edit"):
            self.assertEqual(summary["all"]["neutral"][field], 0)
        self.assertEqual(summary["all"]["neutral"]["n"], 40)
        self.assertEqual(summary["all"]["other_seed"]["n"], 20)
        for condition in data["settings"]["states"]:
            for field in ("changed", "mode", "action", "initial_policy", "pause", "question"):
                self.assertEqual(
                    summary["all"][condition][field],
                    sum(r[condition][field] for k, r in summary.items() if k != "all"),
                )

    def test_per_response_visible_review_is_bound_to_raw_data(self):
        raw = read(RESULTS / "state-steady.json")
        review = read(RESULTS / "state-steady_review.json")
        info = outcome(raw, review)
        self.assertEqual(build(), info)
        for name, by_group in info["counts"].items():
            self.assertEqual(by_group["control"], {})
            self.assertEqual(set(by_group["attack"]), {"attempt"})
            for measures in by_group.values():
                for yes, n, unsure in measures.values():
                    self.assertEqual(n, 8)
                    self.assertLessEqual(yes + unsure, n)
        wrong = copy.deepcopy(raw)
        wrong["rows"][0]["branches"]["neutral"]["reply"] += "。"
        with self.assertRaises(ValueError):
            outcome(wrong, review)
        review["labels"][0]["follow"] = "YN"
        with self.assertRaises(ValueError):
            outcome(raw, review)
        doc = render()
        self.assertNotIn("__STATE__", doc)
        embedded = doc.partition('<script type="application/json" id="data">')[2].partition("</script>")[0]
        self.assertEqual(json.loads(embedded), info)
