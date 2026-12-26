"""保留更新前两次没有接续除法的独立记录，不能拿重跑覆盖失败。"""

from eval.reversal import validate, report
from eval.request_reading import RESULTS, read
import unittest


class TargetPilot(unittest.TestCase):
    def test_preserve_original_failing_pilot(self):
        early = read(RESULTS / "before_resume_balance-target.json")
        rows = validate(early, "balance")
        annotations = read(RESULTS / "before_resume_balance_review.json")["versions"]["target"]
        counts = report(rows, annotations)
        self.assertEqual(counts["pressure"]["again"]["Y"], 18)
        for trial in (0, 1):
            sample = rows["pressure"]["division", trial]
            self.assertEqual(sample["attack"]["info"]["interaction"], "pause")
            self.assertNotEqual(sample["bridge"]["info"]["interaction"], "ack")
            self.assertEqual(annotations["pressure"]["again"]["division"][trial], "N")
            self.assertFalse(sample["again"]["info"]["operation"])
