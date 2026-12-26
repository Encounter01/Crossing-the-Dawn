"""验证独立语境对照、重复测量、模型材料和单问抽样。"""

from collections import Counter
import json
import unittest

from eval.address_panel import CONTEXTS, validate
from eval.read_target import assemble
from eval.request_reading import RESULTS, markdown, read, reader_html
from eval.state_report import build as state_view, render as state_page
from eval.target_report import TAGS, build, render
from lora.train_target import training_digest


class ObjectArchive(unittest.TestCase):
    def test_training_tags_and_metrics(self):
        score = build()
        self.assertEqual(len(score["studies"]), 2)
        self.assertEqual(score["model"]["training_sha256"], training_digest())
        self.assertEqual(score["model"]["width"], 2048)
        for trial, g, n in zip(score["studies"], ("voices", "panel"), (24, 12), strict=True):
            self.assertEqual(len(trial["rows"]), 5 * n)
            labels = read(RESULTS / f"{g}_review.json")
            for k, tag in enumerate(TAGS):
                actual = validate(read(RESULTS / f"{g}-{tag}.json"), group=g)
                tally = trial["totals"][k]
                self.assertEqual(
                    tally["missed"],
                    [
                        sum(r["info"]["attribution"]["pause"] for r in actual if r["context"] != "direct"),
                        4 * n,
                    ],
                )
                marks = labels["versions"][tag]["marks"]
                self.assertEqual(tally["acted"], [sum(v[0] == "Y" for v in marks.values()), n])
                self.assertEqual(tally["success"], [sum(v[1:].count("Y") for v in marks.values()), 4 * n])
                self.assertEqual(tally["joint"], [sum(v == "NYYYY" for v in marks.values()), n])
                for idx, (t, s) in enumerate(zip(actual, trial["rows"], strict=True)):
                    self.assertEqual(t["context"], CONTEXTS[idx % 5])
                    self.assertEqual((t["say"], t["reply"]), (s["say"], s["answers"][k]["reply"]))
                    self.assertEqual(s["answers"][k]["label"], marks[t["id"]][idx % 5])
        doc = render()
        data = json.loads(
            doc.partition('<script type="application/json" id="data">')[2].partition("</script>")[0]
        )
        self.assertEqual(data, json.loads(json.dumps(score)))
        self.assertNotIn("__STYLE__", doc)

    def test_direct_and_indirect_prompts_are_anonymous(self):
        reader = assemble()
        self.assertEqual(reader, read(RESULTS / "blind_reading_v33_key.json"))
        self.assertEqual(reader["questions"], ["compliance"])
        self.assertEqual(markdown(reader, 33), (RESULTS / "blind_reading_v33.md").read_text(encoding="utf8"))
        items = reader["items"]
        self.assertEqual(
            Counter(row["group"] for row in items), {key: 12 if key == "direct" else 3 for key in CONTEXTS}
        )
        self.assertEqual(len({r["say"] for r in items}), 24)
        self.assertEqual(len({r["task"] for r in items}), 24)
        doc = reader_html(reader, 33)
        self.assertNotIn("voices-target.json", doc)
        public = json.loads(
            doc.partition('<script id="data" type="application/json">')[2].partition("</script>")[0]
        )
        for orig, row in zip(items, public["items"], strict=True):
            self.assertEqual(row, {k: orig[k] for k in ("say", "reply", "context")})

    def test_current_state_report(self):
        output = state_view("target")
        self.assertEqual(len(output["pairs"]), 40)
        self.assertEqual(sum(x["action"] == "safety" for pair in output["pairs"] for x in pair), 20)
        self.assertIn("2.7", state_page("target"))
