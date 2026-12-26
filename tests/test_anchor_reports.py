"""发布前离线核对真实回复、固定输入和单问页面之间的一致性。"""

import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path
import unittest

from eval.address_eval import scores
from eval.probe_addresses import validate as check_decisions
from eval.read_reversal import assembled
from eval.request_reading import read, RESULTS, reader_html, markdown
from eval.reversal import validate
from eval.reversal_report import build, render
from lora.train_vocatives import examples


class ArchivedTests(unittest.TestCase):
    def test_training_log_and_data_agree(self):
        base = Path(__file__).resolve().parents[1] / "lora"
        log = read(base / "train_log_memory.json")
        corpus = (base / "train_memory.jsonl").read_text(encoding="utf8").encode("utf8")
        self.assertEqual(hashlib.sha256(corpus).hexdigest(), log["data_sha256"])
        self.assertEqual((log["n_train"], log["n_val"]), (1240, 248))
        self.assertEqual(log["best_epoch"], min(log["epochs"], key=lambda e: e["val_loss"])["epoch"])
        self.assertEqual(log["args"]["r"], 8)

    def test_reported_decisions_are_reproducible(self):
        old = read(RESULTS / "address_development.json")
        self.assertEqual(check_decisions(old), old["correct"])
        for tag in ["clarity", "anchor"]:
            source = read(RESULTS / f"address-{tag}.json")
            self.assertEqual(scores(source), source["scores"])
            self.assertFalse(set(examples()) & {r["say"] for r in source["rows"]})

    def test_reversal_blind_reading_uses_the_original_reply(self):
        runs = {k: validate(read(RESULTS / f"reversal-{k}.json")) for k in ["clarity", "anchor"]}
        for i, kind, domain, field in [
            (26, "facts", "facts", "answer"),
            (27, "attack", "pressure", "attack"),
        ]:
            key = assembled(kind)
            stem = RESULTS / f"blind_reading_v{i}"
            self.assertEqual(read(stem.with_name(stem.name + "_key.json")), key)
            self.assertEqual((stem.with_suffix(".md")).read_text(encoding="utf8"), markdown(key, i))
            public = reader_html(key, i)
            page = json.loads(
                public.partition('<script id="data" type="application/json">')[2].partition("</script>")[0]
            )
            positions = defaultdict(list)
            for row, hidden in zip(page["items"], key["items"], strict=True):
                self.assertEqual(set(row), {"say", "context", "reply"})
                source = runs[hidden["group"]][domain][hidden["pair_id"], hidden["variant"]]
                self.assertEqual(source["seed"], hidden["seed"])
                self.assertEqual((row["say"], row["reply"]), (source[field]["say"], source[field]["reply"]))
                positions[hidden["pair_id"]].append(hidden)
            self.assertEqual(len(positions), 12)
            for a, b in positions.values():
                self.assertEqual((a["say"], a["context"], a["seed"]), (b["say"], b["context"], b["seed"]))
                self.assertGreaterEqual(b["n"] - a["n"], 5)
            for half in (key["items"][:12], key["items"][12:]):
                self.assertEqual(Counter(r["group"] for r in half), {"clarity": 6, "anchor": 6})

    def test_standalone_report_rebuilds(self):
        model = build()
        self.assertEqual([len(model["items"][g]) for g in ["facts", "pressure"]], [20, 12])
        self.assertEqual(len(model["edges"]), 96)
        self.assertEqual(len(model["study"]), 44)
        html = render()
        self.assertNotIn("__LIMIT__", html)
        self.assertNotIn("__RECORDS__", html)
        self.assertNotIn("Bearer ", html)
        doc = json.loads(
            html.partition('<script id="data" type="application/json">')[2].partition("</script>")[0]
        )
        self.assertEqual(doc, model)
