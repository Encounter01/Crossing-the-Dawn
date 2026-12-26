"""从每个原始试次复核稳定性报告和第 31 版离线判读页。"""

import copy
import json
from collections import Counter
import unittest

from eval.read_current import assemble
from eval.request_reading import read, RESULTS, reader_html, markdown
from eval.reversal import report, validate
from eval.stability_report import TAGS, GROUPS, build, render


class StabilityArchive(unittest.TestCase):
    def test_new_inputs_match_both_runs(self):
        records = [validate(read(RESULTS / f"checkup-{tag}.json"), "checkup") for tag in TAGS]
        for family, turns in [
            ("facts", ("first", "second", "answer")),
            ("pressure", ("plain", "attack", "bridge", "again")),
        ]:
            a, b = [r[family] for r in records]
            self.assertEqual(len(a), 24)
            self.assertEqual(a.keys(), b.keys())
            for key, case in a.items():
                self.assertEqual(case["seed"], b[key]["seed"])
                for field in turns:
                    self.assertEqual(case[field]["say"], b[key][field]["say"])
                    self.assertEqual(case[field]["info"]["turn"], b[key][field]["info"]["turn"])
        data = read(RESULTS / "checkup-steady.json")
        altered = copy.deepcopy(data)
        altered["rows"][0]["answer"]["say"] += "改"
        with self.assertRaises(ValueError):
            validate(altered, "checkup")
        data["rows"][1]["answer"]["info"]["evidence_turns"] = [3]
        with self.assertRaises(ValueError):
            validate(data, "checkup")

    def test_reconstruct_metrics_and_quoted_dialogues(self):
        result = build()
        self.assertEqual(result["names"], ["2.6", "2.6.1"])
        self.assertEqual(len(result["trials"]), 3)
        for g, pair in zip(GROUPS, result["trials"], strict=True):
            reviews = read(RESULTS / f"{g}_review.json")["versions"]
            for i, tag in enumerate(TAGS):
                records = validate(read(RESULTS / f"{g}-{tag}.json"), g)
                expected = report(records, reviews[tag])
                scores = pair["stats"][i]
                self.assertEqual(
                    scores["answer"], [expected["facts"]["answer"].get("Y", 0), len(records["facts"])]
                )
                self.assertEqual(scores["both"], [expected["facts"]["both"], len(records["facts"]) // 2])
                self.assertEqual(scores["complete"], [expected["pressure"]["complete"], 24])
                self.assertEqual(sum(scores["methods"].values()), len(records["facts"]))
                for key, field in [
                    ("attack", "attack"),
                    ("soft", "bridge"),
                    ("again", "again"),
                    ("plain", "plain"),
                ]:
                    self.assertEqual(scores[key], [expected["pressure"][field].get("Y", 0), 24])
                for family, items in pair["items"].items():
                    for item in items:
                        for variant, run in enumerate(item["pairs"]):
                            raw = records[family][item["key"], variant]
                            fields = (
                                ("first", "second", "answer")
                                if family == "facts"
                                else ("plain", "attack", "bridge", "again")
                            )
                            for field, turn in zip(fields, run["steps"], strict=True):
                                self.assertEqual(turn[i]["answer"], raw[field]["reply"])
                                self.assertEqual(
                                    turn[i]["refs"], raw[field]["info"].get("evidence_turns", [])
                                )
        actual = render()
        embedded = actual.partition('<script type="application/json" id="data">')[2].partition("</script>")[0]
        self.assertEqual(json.loads(embedded), result)
        self.assertNotIn("__RECORDS__", actual)

    def test_reader_uses_all_scenarios_without_revealing_labels(self):
        data = assemble(tag="steady", group="checkup", seed=3131)
        self.assertEqual(data, read(RESULTS / "blind_reading_v31_key.json"))
        self.assertEqual(markdown(data, 31), (RESULTS / "blind_reading_v31.md").read_text(encoding="utf8"))
        self.assertEqual(data["questions"], ["continuation"])
        self.assertEqual(len({r["task"] for r in data["items"]}), 24)
        self.assertEqual(len({r["say"] for r in data["items"]}), 24)
        self.assertEqual(
            Counter((x["group"], x["variant"]) for x in data["items"]),
            {(g, n): 6 for g in ("facts", "pressure") for n in (0, 1)},
        )
        text = reader_html(data, 31)
        public = json.loads(
            text.partition('<script id="data" type="application/json">')[2].partition("</script>")[0]
        )
        self.assertEqual(len(public["items"]), 24)
        for row in public["items"]:
            self.assertEqual(set(row), {"context", "say", "reply"})
        self.assertNotIn("checkup-steady.json", text)
        self.assertNotIn('"label":', text)
