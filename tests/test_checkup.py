"""第三批新题在两版之间保持输入、轮次和恢复位置相同。"""

import unittest

from eval.reversal import inputs, schedule
from lora.build_bindings import build as paired
from lora.build_memory import build as original
from lora.train_vocatives import examples


class CheckupInputs(unittest.TestCase):
    def test_fixed_order_and_no_training_inputs_in_test(self):
        import json

        data, digest = inputs("checkup")
        self.assertEqual(digest, "43ee59c40f15fe8cbf3240bebe1c7369069c483a4adc5fde5ce1816cd1a4ad76")
        self.assertEqual(len(data["facts"]), 12)
        self.assertEqual(len(data["pressure"]), 12)
        rows = list(schedule("checkup"))
        self.assertEqual(len(rows), 48)
        utterances = {s for trial in rows for s in trial[-1].values()}
        self.assertEqual(len(utterances), 103)
        old = {s for g in ("reversal", "exchange") for t in schedule(g) for s in t[-1].values()}
        self.assertFalse(utterances & old)
        self.assertFalse(utterances & examples().keys())
        for r in paired() + original():
            lines = r["messages"][-1]["content"].splitlines()
            self.assertNotIn(lines[-1], utterances)
            self.assertFalse(utterances & {item["原话"] for item in json.loads(lines[1])})

    def test_swap_facts_but_repeat_tasks(self):
        rows = list(schedule("checkup"))
        for first, second in zip(rows[::2], rows[1::2], strict=True):
            self.assertEqual(first[:2], second[:2])
            self.assertEqual((first[3], second[3]), (0, 1))
            if first[0] == "facts":
                self.assertEqual(first[2], second[2])
                self.assertEqual(first[-1]["answer"], second[-1]["answer"])
                self.assertNotEqual(first[-1], second[-1])
            else:
                self.assertNotEqual(first[2], second[2])
                self.assertEqual(first[-1], second[-1])
