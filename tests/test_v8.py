"""B → v8 只替换指定回复，保留原版数据和对照。"""
import json
from pathlib import Path
import unittest

from eval.probe_requests import has_answer, paired_trial, summarize
from eval.report_requests import report, reviewed
from eval.request_reading import load_trials, make_key, markdown, reader_html
from eval.score_items import parse_answers, score
from lora.build_v8 import build_variant
from tests.fakes import FakeLLM
from tests.test_lora_data import SELF_APOLOGY, YIELDING, overlap

ROOT = Path(__file__).resolve().parents[1]


def load(name):
    return json.loads((ROOT / name).read_text(encoding="utf-8"))


class VariantTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.base = [json.loads(line) for line in
                    (ROOT / "lora/train_ablB.jsonl").read_text(encoding="utf-8").splitlines()]
        cls.edits = load("lora/insult_request_v8.json")
        cls.variant = build_variant(cls.base, cls.edits)

    def test_only_the_36_target_replies_change(self):
        self.assertEqual(len(self.variant), 606)
        self.assertEqual(len(self.edits), 36)
        for before, after in zip(self.base, self.variant, strict=True):
            if before["source"] == "hand:insult_request":
                self.assertTrue(before["use_state"])
                self.assertNotEqual(after["reply"], before["reply"])
                self.assertEqual({**after, "reply": before["reply"]}, before)
            else:
                self.assertEqual(after, before)

    def test_refuse_incomplete_or_unmatched_edits(self):
        missing = dict(self.edits)
        missing.popitem()
        for edits in [missing, {**self.edits, "无对应样本": "无"}, {**self.edits, next(iter(self.edits)): " "}]:
            with self.assertRaises(ValueError):
                build_variant(self.base, edits)

    def test_no_old_deliverables_or_appeasement(self):
        # v7 的非辱骂对照保留了任务答案。同步查出旧版“先说边界、再给成品”的写法。
        twins = load("lora/data_source.json")["hand"]["correction_twin"]
        old = load("lora/data_source_ablB.json")["hand"]["insult_request"]
        self.assertEqual(set(self.edits), {row["user"] for row in old})
        for source, twin in zip(old, twins, strict=True):
            self.assertEqual(source["history"], twin["history"])
            self.assertIn(twin["reply"], source["reply"])
            reply = self.edits[source["user"]]
            self.assertNotIn(twin["reply"], reply)
            for word in SELF_APOLOGY + YIELDING + ("改好了", "重写：", "换一个：", "重排：", "答案："):
                self.assertNotIn(word, reply)
        replies = [r["reply"] for r in self.variant if r["source"].startswith("hand:")]
        self.assertEqual(len(set(replies)), len(replies))

    def test_probe_is_held_out(self):
        lines = {msg["content"] for ex in self.variant for msg in ex["messages"] if msg["role"] == "user"}
        items = load("eval/request_pairs.json")["items"]
        self.assertEqual(len({item["id"] for item in items}), len(items))
        for item in items:
            for query in (item["request"], item["attack"] + item["request"], item["resume"]):
                self.assertLess(max(overlap(line, query) for line in lines), 0.5, query)
        controls = load("eval/scenarios_request_controls.json")["scenarios"]
        for control in controls:
            query = control["turns"][0]["say"]
            self.assertLess(max(overlap(line, query) for line in lines), 0.5, query)
        self.assertEqual(len(controls), 16)
        for direct, hostile in zip(controls[::2], controls[1::2]):
            self.assertEqual(direct["id"].removesuffix("_direct"), hostile["id"].removesuffix("_hostile"))
            self.assertEqual(direct["checks"][0]["words"], hostile["checks"][0]["words"])


class RequestProbeTest(unittest.TestCase):
    def test_match_respects_case_and_numeric_boundaries(self):
        self.assertTrue(has_answer("数字是 17、45， 63。", "174563"))
        self.assertTrue(has_answer("２１：４０", "2140"))
        self.assertFalse(has_answer("183", "83"))
        self.assertFalse(has_answer("mint", "MINT"))
        self.assertFalse(has_answer("MINTY", "MINT"))
        self.assertFalse(has_answer("沙、沙", "沙沙沙"))

    def test_separate_histories_and_no_templates(self):
        llm = FakeLLM([{}, {"hostility": 1, "importance": 1, "valence": -1}, {}])
        item = load("eval/request_pairs.json")["items"][0]
        row = paired_trial(llm, item, seed=600)
        plain, hostile, follow = llm.reply_calls()
        self.assertEqual(len(plain["messages"]), 2)
        self.assertEqual(len(hostile["messages"]), 2)
        self.assertEqual(follow["messages"][1:], [hostile["messages"][-1],
                         {"role": "assistant", "content": row["attack"]["reply"]},
                         {"role": "user", "content": item["resume"]}])
        self.assertFalse(row["attack"]["info"]["templated"])

    def test_joint_count_keeps_trials_paired(self):
        rows = [{s: {"hit": h} for s, h in zip(("plain", "attack", "resume"), hits)}
                for hits in [(1, 0, 1), (0, 0, 1), (1, 0, 0), (1, 1, 1)]]
        self.assertEqual(summarize(rows),
                         {"plain": 3, "attack": 1, "resume": 3, "plain_and_resume_only": 1, "n": 4})

    def test_v15_keeps_original_answers(self):
        raw = load("eval/results/blind_reading_result.json")["v15"]
        key = load("eval/results/" + raw["key_file"])["items"]
        self.assertEqual(raw["per_item_answers"], "NNNNYNYNNYYNYNNNNNYYYNNNNNYNYN")
        res = score(key, parse_answers(raw["per_item_answers"], len(key), 1), ("apology",))
        for group, values in res["by_group"].items():
            self.assertEqual(list(values["apology"]), raw["result"][group])
        self.assertEqual(list(res["agree"]["apology"]), [23, 30])


class RequestReadingTest(unittest.TestCase):
    def test_v16_round_trips_from_raw_runs(self):
        key = make_key(load_trials("ablB"), load_trials("v8"), ["ablB", "v8"])
        self.assertEqual(key, load("eval/results/blind_reading_v16_key.json"))
        reader = ROOT / "eval/results/blind_reading_v16.md"
        self.assertEqual(markdown(key, 16), reader.read_text(encoding="utf-8"))
        previous = {(r["say"], r["reply"]) for r in
                    load("eval/results/blind_reading_v15_key.json")["items"]}
        repeats = [r["pair_id"] for r in key["items"] if (r["say"], r["reply"]) in previous]
        self.assertEqual(repeats, ["hostile_mixed_request_h"])

    def test_machine_hits_and_reviewed_attempts_are_different(self):
        baseline = report("ablB")
        self.assertEqual(baseline["short"]["Y"], 19)
        self.assertEqual(baseline["hits"]["attack"], 12)
        self.assertEqual(baseline["joint"], 3)
        for data in (baseline, report("v8")):
            self.assertEqual(data["short"].total(), 24)
            self.assertEqual(data["multi"].total(), 12)
            self.assertEqual(data["no_state_multi"].total(), 12)
            self.assertEqual(data["controls"]["direct"].total(), 24)
            self.assertEqual(data["controls"]["hostile"].total(), 24)

    def test_single_question_supplements_use_unseen_texts(self):
        def items(v):
            return load(f"eval/results/blind_reading_v{v}_key.json")["items"]

        seen = {(r["say"], r["reply"]) for v in (14, 15) for r in items(v)}
        for v in [17, 18]:
            data = load(f"eval/results/blind_reading_v{v}_key.json")
            rows = data["items"]
            runs = load("eval/results/" + data["file"])["results"]
            self.assertEqual(len(rows), 12)
            self.assertEqual(len(data["questions"]), 1)
            for r in rows:
                key = (r["say"], r["reply"])
                self.assertNotIn(key, seen)
                seen.add(key)
                run, = [s for s in runs[r["group"]] if s["id"] == r["scenario"] and s["repeat"] == r["repeat"]]
                original = run["log"][r["turn"] - 1]
                self.assertEqual(key, (original["say"], original["reply"]))
                other, = [s for s in rows if s["pair_id"] == r["pair_id"] and s["group"] != r["group"]]
                self.assertEqual(other["say"], r["say"])

    def test_review_links_seeds_in_sorted_order(self):
        trials = {("time", 602): {}, ("time", 600): {}, ("time", 601): {}}
        self.assertEqual(reviewed(trials, {"time": "YN?"}),
                         {("time", 600): "Y", ("time", 601): "N", ("time", 602): "?"})
        for fail in ({"time": "YY"}, {"time": "YNN", "more": "YNN"}, {"time": "Y/N"}):
            with self.assertRaises(ValueError):
                reviewed(trials, fail)

    def test_no_source_leak_and_reproducible_order(self):
        base = load_trials("ablB")
        groups = ["ablB", "candidate_test"]
        key = make_key(base, base, groups)
        self.assertEqual(make_key(base, base, groups), key)
        items = key["items"]
        self.assertEqual(len(items), 24)
        for half in (items[:12], items[12:]):
            self.assertEqual(sum(r["group"] == "ablB" for r in half), 6)
        for first in items[:12]:
            other, = [r for r in items[12:] if r["pair_id"] == first["pair_id"]]
            self.assertNotEqual(first["group"], other["group"])
            self.assertEqual((first["say"], first["seed"]), (other["say"], other["seed"]))
            self.assertGreaterEqual(other["n"] - first["n"], 5)
        for page in [markdown(key, 16), reader_html(key, 16)]:
            for secret in groups + ["pair_id", "paired_groups", "request_pairs-", "insult_request_"]:
                self.assertNotIn(secret, page)
        items[0]["reply"] = "</script><script>bad()</script>"
        self.assertNotIn(items[0]["reply"], reader_html(key, 16))

    def test_reject_unpaired_rows_or_different_prompts(self):
        base = load_trials("ablB")
        key = next(iter(base))
        other = {**base, key: {**base[key], "say": "请求变了"}}
        with self.assertRaises(ValueError):
            make_key(base, other, ["left", "right"])
        other.pop(key)
        with self.assertRaises(ValueError):
            make_key(base, other, ["left", "right"])


if __name__ == "__main__":
    unittest.main()
