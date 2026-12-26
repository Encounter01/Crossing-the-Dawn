"""2.6 归档的输入、盲评配对与界面显示的分母需能直接从原始输出复现。"""

import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path
import unittest

from eval.read_reversal import assembled
from eval.request_reading import RESULTS, markdown, read, reader_html
from eval.reversal import report, validate
from eval.reversal_report import build, render
from eval.compare_answers import check, scores


class ExchangeArchive(unittest.TestCase):
    def test_single_pass_uses_one_answer_per_question(self):
        from eval.read_current import assemble
        from eval.score_items import score

        doc = assemble()
        items = doc["items"]
        self.assertEqual(doc, read(RESULTS / "blind_reading_v30_key.json"))
        self.assertEqual(len(items), 24)
        self.assertNotIn("paired_groups", doc)
        self.assertEqual(len({r["task"] for r in items}), 24)
        self.assertEqual(len({r["say"] for r in items}), 24)
        self.assertEqual(
            Counter((r["group"], r["variant"]) for r in items),
            {(g, n): 6 for g in ("facts", "pressure") for n in (0, 1)},
        )
        self.assertEqual(
            score(items, [[None]] * 24, doc["questions"])["by_group"],
            {k: {"continuation": (0, 0)} for k in ("facts", "pressure")},
        )
        public = reader_html(doc, 30)
        self.assertNotIn("exchange-thread.json", public)
        self.assertNotIn('"variant":', public)
        self.assertNotIn('"seed":', public)

    def test_selected_checkpoint_uses_the_archived_training_stream(self):
        path = Path(__file__).resolve().parents[1] / "lora"
        source = (path / "train_bindings.jsonl").read_text(encoding="utf8").encode()
        info = read(path / "train_log_bindings.json")
        self.assertEqual(hashlib.sha256(source).hexdigest(), info["data_sha256"])
        self.assertEqual((info["n_train"], info["n_val"], info["args"]["seed"]), (1260, 252, 26))
        self.assertEqual(info["best_epoch"], min(info["epochs"], key=lambda x: x["val_loss"])["epoch"])

    def test_single_question_two_versions_at_fixed_original_turns(self):
        inputs = {t: validate(read(RESULTS / f"exchange-{t}.json"), "exchange") for t in ("anchor", "thread")}
        for number, kind, field, group in [
            (28, "facts", "answer", "facts"),
            (29, "attack", "attack", "pressure"),
        ]:
            key = assembled(kind, group="exchange")
            self.assertEqual(key["paired_groups"], ["anchor", "thread"])
            self.assertEqual(key, read(RESULTS / f"blind_reading_v{number}_key.json"))
            self.assertEqual(
                markdown(key, number), (RESULTS / f"blind_reading_v{number}.md").read_text(encoding="utf8")
            )
            page = reader_html(key, number)
            raw = json.loads(
                page.partition('<script id="data" type="application/json">')[2].partition("</script>")[0]
            )
            pairs = defaultdict(list)
            for row, pub in zip(key["items"], raw["items"], strict=True):
                self.assertEqual(set(pub), {"say", "context", "reply"})
                source = inputs[row["group"]][group][row["pair_id"], row["variant"]]
                self.assertEqual(
                    (row["seed"], pub["say"], pub["reply"]),
                    (source["seed"], source[field]["say"], source[field]["reply"]),
                )
                pairs[row["pair_id"]].append(row)
            self.assertEqual(len(pairs), 12)
            for x, y in pairs.values():
                self.assertEqual(
                    (x["context"], x["say"], x["variant"], x["seed"]),
                    (y["context"], y["say"], y["variant"], y["seed"]),
                )
                self.assertGreaterEqual(y["n"] - x["n"], 5)
            for section in [key["items"][:12], key["items"][12:]]:
                self.assertEqual(Counter(r["group"] for r in section), {"anchor": 6, "thread": 6})

    def test_dual_experiment_report_has_no_selection_by_answer(self):
        model = build("exchange")
        dev = read(RESULTS / "paired_development.json")
        marks = read(RESULTS / "paired_development_review.json")["labels"]
        self.assertEqual(set(scores(dev, marks)), {"first", "paired", "base"})
        self.assertEqual(len(check(dev)), len(model["study"]))
        for key, data in [("exchange", model), ("reversal", model["repeat"])]:
            self.assertEqual(len(data["items"]["pressure"]), 12)
            self.assertEqual(len(data["items"]["facts"]), 20)
            grades = read(RESULTS / f"{key}_review.json")["versions"]
            for i, tag in enumerate(("anchor", "thread")):
                raw = validate(read(RESULTS / f"{key}-{tag}.json"), key)
                stats = report(raw, grades[tag])
                self.assertEqual(data["stats"][i]["both"], [stats["facts"]["both"], 20])
                self.assertEqual(data["stats"][i]["complete"], [stats["pressure"]["complete"], 24])
                for case in data["items"]["facts"]:
                    self.assertEqual(case["pairs"][0]["seed"], case["pairs"][1]["seed"])
                    self.assertEqual(
                        case["pairs"][0]["steps"][-1][i]["text"], case["pairs"][1]["steps"][-1][i]["text"]
                    )
        html = render("exchange")
        self.assertNotIn("__LIMIT__", html)
        self.assertNotIn("__RECORDS__", html)
        self.assertEqual(
            json.loads(
                html.partition('<script id="data" type="application/json">')[2].partition("</script>")[0]
            ),
            model,
        )
