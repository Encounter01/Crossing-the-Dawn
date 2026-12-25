"""严禁将新一轮对照题作为完整训练输入。"""

import unittest

from eval.carryover import schedule
from eval.scope_probe import read_cases
from lora.fit_critique import stance_examples
from lora.train_scope import examples
from dawn.attribution_rules import attribution_parts


class ScopeChecks(unittest.TestCase):
    def test_comma_selection_requires_a_task_and_an_addressee(self):
        self.assertEqual(
            attribution_parts("你真是不堪一击，算一下进货金额。"), ["你真是不堪一击，", "算一下进货金额。"]
        )
        for msg in [
            "请把“你真没用，给我滚”改得得体一些。",
            "在门口等你，两点半见。",
            "这是我同事说的话，你收下吧。",
            "麻烦把 17,200 元改写为中文。",
        ]:
            self.assertEqual(attribution_parts(msg), [msg])

    def test_new_examples_and_reserved_prompts(self):
        labels = examples()
        self.assertEqual((len(labels), sum(labels.values())), (850, 366))
        self.assertTrue(stance_examples().items() <= labels.items())
        cases, digest = read_cases()
        self.assertEqual(len(cases), 60)
        self.assertEqual(digest, "ef8e9a3fe66a5e02b91940d8eb9ea02471bf05974bf89a27f14e4ff7a216d855")
        prompts = {s for group, s in cases.values()}
        for _, _, case in schedule():
            prompts.update(case["turns"])
            if "control" in case:
                prompts.add(case["control"])
        self.assertFalse(set(labels) & prompts)
