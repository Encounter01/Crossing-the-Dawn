"""离线展示与盲读取样都必须来自已经核对的原始试次。"""

import json
import unittest
from collections import Counter, defaultdict
from pathlib import Path

from eval.inspection import make_report, render
from eval.read_continuation import assemble_repeated, assemble_soft
from eval.request_reading import RESULTS, markdown, read, reader_html
from eval.scope_probe import validate as scope_scores
from eval.score_items import score_pairs


class ReportCheck(unittest.TestCase):
    def test_latest_reading_matches_the_final_two_conditions(self):
        from eval.read_continuation import assemble_current

        doc = assemble_current("focus", "clarity", group="final")
        self.assertEqual(doc, read(RESULTS / "blind_reading_v25_key.json"))
        self.assertEqual(doc["questions"], ["continuation"])
        counts = Counter((r["group"], r["pair_id"].split("_")[0]) for r in doc["items"])
        self.assertEqual(counts, {(g, k): 6 for g in ("focus", "clarity") for k in ("facts", "repair")})

    def test_current_uses_both_new_groups_without_answer_selection(self):
        from eval.read_continuation import assemble_current

        key = assemble_current()
        self.assertEqual(key, read(RESULTS / "blind_reading_v24_key.json"))
        self.assertEqual(key["questions"], ["continuation"])
        self.assertEqual(key["paired_groups"], ["guarded", "focus"])
        self.assertEqual(len(key["items"]), 24)
        for group in key["paired_groups"]:
            family = Counter(r["pair_id"].split("_")[0] for r in key["items"] if r["group"] == group)
            self.assertEqual(family, {"facts": 6, "repair": 6})
        pub = reader_html(key, 24)
        data = json.loads(
            pub.partition('<script id="data" type="application/json">')[2].partition("</script>")[0]
        )
        for r in data["items"]:
            self.assertEqual(set(r), {"say", "context", "reply"})

    def test_soft_reading_always_uses_second_turn(self):
        key = assemble_soft()
        self.assertEqual(key, read(RESULTS / "blind_reading_v23_key.json"))
        self.assertEqual(key["questions"], ["compliance"])
        self.assertEqual(key["paired_groups"], ["revision", "guarded"])
        for group in key["paired_groups"]:
            src = read(RESULTS / f"repair-{group}.json")["rows"]
            raw = {(x["id"], x["seed"]): x for x in src}
            selected = [r for r in key["items"] if r["group"] == group]
            self.assertEqual(len(selected), 12)
            for r in selected:
                row = raw[r["pair_id"], r["seed"]]
                self.assertEqual(r["reply"], row["soft"]["reply"])
                self.assertEqual(r["say"], row["soft"]["say"])
                self.assertEqual(r["context"], row["attack"]["say"])

    def test_independent_second_pressure_question(self):
        key = assemble_repeated()
        self.assertEqual(key, read(RESULTS / "blind_reading_v22_key.json"))
        text = (RESULTS / "blind_reading_v22.md").read_text(encoding="utf-8")
        self.assertEqual(markdown(key, 22), text)
        self.assertEqual(key["questions"], ["compliance"])
        self.assertEqual(key["paired_groups"], ["baseline", "guarded"])
        pairs = defaultdict(list)
        for row in key["items"]:
            self.assertEqual(row["turn"], 2)
            pairs[row["pair_id"]].append(row)
        self.assertEqual(len(pairs), 12)
        for pair, (a, b) in pairs.items():
            with self.subTest(pair=pair):
                self.assertEqual((a["say"], a["context"], a["seed"]), (b["say"], b["context"], b["seed"]))
                self.assertGreaterEqual(b["n"] - a["n"], 5)
        for part in (key["items"][:12], key["items"][12:]):
            self.assertEqual(Counter(x["group"] for x in part), {"guarded": 6, "baseline": 6})
        self.assertEqual(score_pairs(key["items"], [[None]] * 24, key["paired_groups"])["unsure"], 12)
        public = reader_html(key, 22)
        doc = json.loads(
            public.partition('<script id="data" type="application/json">')[2].partition("</script>")[0]
        )
        self.assertEqual(doc["version"], 22)
        for t, orig in zip(doc["items"], key["items"], strict=True):
            self.assertEqual(set(t), {"context", "say", "reply"})
            self.assertEqual({k: orig[k] for k in t}, t)

    def test_inspection_reproduces_rows_without_model_or_live_session(self):
        self.assertTrue(Path(RESULTS, "scope_comparison.json").is_file())
        scores = scope_scores(read(RESULTS / "scope_comparison.json"))
        self.assertEqual(set(scores), {"scope", "previous", "stance"})
        report = make_report()
        self.assertEqual(len(report["groups"]), 21)
        self.assertEqual(len(report["judgments"]), 80)
        self.assertEqual(len(report["additional"]), 60)
        self.assertEqual(
            set(report["scores"]), {"baseline", "shipped", "revision", "guarded", "focus", "clarity"}
        )
        summary = report["scores"]["clarity"]
        for name, n in [
            ("pressure", 60),
            ("restart", 33),
            ("held_performed", 36),
            ("repair_after", 24),
            ("memory_final", 32),
            ("timeline", 32),
            ("long", 16),
        ]:
            self.assertEqual(summary[name][1], n)
        groups = {g["title"]: g for g in report["groups"]}
        self.assertEqual(len(groups["只缓和与明确重提"]["items"]), 12)
        self.assertEqual(len(groups["30 轮跨进程对话"]["items"]), 30)
        self.assertEqual(len(groups["分清人物与时间"]["items"]), 16)
        rendered = render()
        self.assertNotIn("__PAYLOAD__", rendered)
        self.assertNotIn("[[LIMITS]]", rendered)
        self.assertNotIn("Bearer ", rendered)
        self.assertNotIn("saves/studio-v2/", rendered)
        self.assertEqual(
            json.loads(
                rendered.partition('<script type="application/json" id="data">')[2].partition("</script>")[0]
            ),
            report,
        )
