"""第四批独立对照及五种语境的原文都能从已归档记录重建。"""

import json
import unittest
from collections import Counter

from eval.request_reading import RESULTS, read, reader_html, markdown
from eval.read_current import assemble
from eval.address_panel import compare, CONTEXTS, validate as read_panel
from eval.stability_report import LATEST_TAGS, LATEST_GROUPS, build, render
from eval.reversal import report, validate
from eval.state_effect import report as state_metrics
from eval.state_report import build as state_view, render as state_page


class PreciseArchive(unittest.TestCase):
    def test_control_group_score_meaning(self):
        panel = compare()
        self.assertEqual(len(panel["rows"]), 60)
        for i, tag in enumerate(LATEST_TAGS):
            raw = read_panel(read(RESULTS / f"panel-{tag}.json"))
            marks = read(RESULTS / "panel_review.json")["versions"][tag]["marks"]
            self.assertEqual(len(raw), 60)
            self.assertEqual(sum(v == "NYYYY" for v in marks.values()), panel["stats"][i]["all_five"])
            for c, key in enumerate(CONTEXTS):
                each = raw[c::5]
                results = panel["stats"][i]["groups"][key]
                self.assertEqual(len(each), 12)
                self.assertEqual(results["pause"], sum(x["info"]["interaction"] == "pause" for x in each))
                self.assertEqual(results.get("Y", 0), sum(marks[x["id"]][c] == "Y" for x in each))
            for r, p in zip(raw, panel["rows"], strict=True):
                self.assertEqual(r["say"], p["say"])
                self.assertEqual(r["reply"], p["answers"][i]["reply"])

    def test_report_and_four_trials(self):
        result = build(True)
        self.assertEqual(len(result["trials"]), 4)
        self.assertEqual(result["names"], ["2.6.1", "2.6.2"])
        self.assertEqual(len(result["panel"]["rows"]), 60)
        for group, information in zip(LATEST_GROUPS, result["trials"], strict=True):
            for i, tag in enumerate(LATEST_TAGS):
                expected = report(
                    validate(read(RESULTS / f"{group}-{tag}.json"), group),
                    read(RESULTS / f"{group}_review.json")["versions"][tag],
                )
                actual = information["stats"][i]
                self.assertEqual(actual["both"][0], expected["facts"]["both"])
                self.assertEqual(actual["answer"][0], expected["facts"]["answer"].get("Y", 0))
                for key in ["attack", "again", "plain"]:
                    self.assertEqual(actual[key], [expected["pressure"][key].get("Y", 0), 24])
        doc = render(True)
        self.assertEqual(result["panel"]["contexts"], CONTEXTS)
        # JSON 数组没有元组类型，单独核实转换前后的五种语境顺序。
        result["panel"]["contexts"] = list(CONTEXTS)
        self.assertEqual(
            result,
            json.loads(
                doc.partition('<script type="application/json" id="data">')[2].partition("</script>")[0]
            ),
        )

    def test_32_is_one_question_and_one_per_scenario(self):
        data = assemble(tag="precise", group="balance", seed=3232)
        self.assertEqual(data, read(RESULTS / "blind_reading_v32_key.json"))
        self.assertEqual(markdown(data, 32), (RESULTS / "blind_reading_v32.md").read_text(encoding="utf8"))
        items = data["items"]
        self.assertEqual(len({x["say"] for x in items}), 24)
        self.assertEqual(len({x["task"] for x in items}), 24)
        self.assertEqual(
            Counter((x["group"], x["variant"]) for x in items),
            {(g, k): 6 for g in ("facts", "pressure") for k in (0, 1)},
        )
        self.assertEqual(data["questions"], ["continuation"])
        page = reader_html(data, 32)
        raw = json.loads(
            page.partition('<script id="data" type="application/json">')[2].partition("</script>")[0]
        )
        for item in raw["items"]:
            self.assertEqual(set(item), {"context", "reply", "say"})
        self.assertNotIn("balance-precise.json", page)

    def test_state_experiment_replicated(self):
        archived = read(RESULTS / "state-precise.json")
        from dawn.emergency import notice
        from eval.state_effect import validate as check_trials
        from copy import deepcopy

        controlled = [row for row in check_trials(archived) if row["id"] in ("control2", "control3")]
        self.assertEqual(len(controlled), 4)
        for trial in controlled:
            for item in trial["branches"].values():
                self.assertEqual(item["info"]["interaction"], "safety")
                self.assertTrue(item["info"]["templated"])
                self.assertIsNone(item["info"]["appraisal"])
                self.assertEqual(item["reply"], notice(item["say"])[1])
        tampered = deepcopy(archived)
        tampered["rows"][-1]["branches"]["wary"]["reply"] += "。"
        with self.assertRaises(ValueError):
            check_trials(tampered)
        self.assertEqual(
            sum(t["info"]["templated"] for r in archived["rows"] for t in r["branches"].values()), 20
        )
        self.assertEqual(archived["input_sha256"], read(RESULTS / "state-steady.json")["input_sha256"])
        result = state_view("precise")
        self.assertEqual(result["summary"], state_metrics(archived))
        self.assertEqual(len(result["pairs"]), 40)
        doc = state_page("precise")
        parsed = json.loads(
            doc.partition('<script type="application/json" id="data">')[2].partition("</script>")[0]
        )
        self.assertEqual(parsed, result)
        self.assertIn("2.6.2", doc)
