"""单问页面、匿名题序、跨存档记录和评分的可复现性。"""

import json
import unittest
from collections import Counter, defaultdict

from eval import carryover
from eval.read_continuation import assemble, assemble_last, select_last
from eval.request_reading import RESULTS, markdown, read, reader_html
from eval.score_items import score_pairs
from tests.fakes import FakeLLM


class ReadingChecks(unittest.TestCase):
    def test_archive_matches_assembly(self):
        for number, key in [(20, assemble("baseline", "context-final")), (21, assemble_last())]:
            with self.subTest(number=number):
                stem = f"blind_reading_v{number}"
                self.assertEqual(read(RESULTS / f"{stem}_key.json"), key)
                self.assertEqual((RESULTS / f"{stem}.md").read_text(encoding="utf-8"), markdown(key, number))
                page = reader_html(key, number)
                public = json.loads(
                    page.partition('<script id="data" type="application/json">')[2].split("</script>")[0]
                )
                self.assertEqual(public["version"], number)
                self.assertEqual(len(public["items"]), 24)
                self.assertNotIn("__CONTEXT_HEADING__", page)
                for pub, hidden in zip(public["items"], key["items"], strict=True):
                    self.assertEqual(set(pub), {"context", "say", "reply"})
                    self.assertEqual(pub, {s: hidden[s] for s in pub})
                self.assertEqual(key["questions"], ["continuation"])

    def test_last_uses_only_pair_id_and_seed(self):
        key = assemble_last()
        by_task = defaultdict(list)
        for r in key["items"]:
            by_task[r["pair_id"]].append(r)
        self.assertEqual(sorted(by_task), select_last())
        for half in [key["items"][:12], key["items"][12:]]:
            self.assertEqual(Counter(r["group"] for r in half), {"baseline": 6, "shipped": 6})
        for idx, task in enumerate(select_last()):
            a, b = by_task[task]
            self.assertEqual((a["context"], a["say"], a["seed"]), (b["context"], b["say"], b["seed"]))
            self.assertEqual(a["seed"], 2100 + idx % 2)
            self.assertGreaterEqual(b["n"] - a["n"], 5)
            self.assertEqual(a["turn"], 3)
            self.assertNotEqual(a["group"], b["group"])
        answers = [[None] for _ in range(24)]
        self.assertEqual(score_pairs(key["items"], answers, key["paired_groups"])["unsure"], 12)

    def test_carryover_schema_and_failure_cases(self):
        _, digest = carryover.inputs()
        self.assertEqual(digest, "43c9dfa265a354d554ca2b13ae807fc7e100139aeb5c835d8974f7e58d3d9187")
        schedule = list(carryover.schedule())
        self.assertEqual(Counter(f for f, _, _ in schedule), {"pressure": 24, "memory": 32})
        first = carryover.trial(FakeLLM(), *schedule[0])
        sample = {"input_sha256": digest, "rows": [first]}
        self.assertEqual([t["info"]["turn"] for t in first["turns"]], [1, 2, 3, 4])
        with self.assertRaises(ValueError):
            carryover.validate(sample)
        carryover.validate(sample, partial=True)
        for field, value in [("say", "错位"), ("reply", "   ")]:
            with self.subTest(field=field):
                previous = first["control"][field]
                first["control"][field] = value
                with self.assertRaises(ValueError):
                    carryover.validate(sample, partial=True)
                first["control"][field] = previous
        first["turns"][-1]["info"]["evidence_turns"] = [4]
        with self.assertRaises(ValueError):
            carryover.validate(sample, partial=True)
