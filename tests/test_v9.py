"""三种语境成组验证。只重放蒸馏数据，不启动 GPU。"""
import json
from pathlib import Path
import random
import unittest

from eval.probe_requests import paired_trial
from lora.build_v9 import make_extension
from lora.validation import validation_mask
from tests.fakes import FakeLLM
from tests.test_lora_data import SELF_APOLOGY, YIELDING, overlap

ROOT = Path(__file__).resolve().parents[1]


def load(path):
    return json.loads((ROOT / path).read_text(encoding="utf-8"))


def lines(path):
    return [json.loads(s) for s in (ROOT / path).read_text(encoding="utf-8").splitlines()]


class RequestFamilyTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.items = load("lora/request_families_v9.json")["items"]
        cls.base = lines("lora/train_v8.jsonl")
        cls.extra = make_extension(cls.items, lambda msgs, policy: "对照回复")

    def test_controls_share_state_and_followup_uses_pause(self):
        self.assertEqual(len(self.items), 24)
        self.assertEqual(len(self.extra), 144)
        for i, item in enumerate(self.items):
            attack, a_off, direct, d_off, resume, r_off = self.extra[i*6:(i+1)*6]
            self.assertEqual(attack["messages"][0], direct["messages"][0])
            self.assertEqual(attack["messages"][-1]["content"], item["attack"] + item["request"])
            self.assertEqual(direct["messages"][-1]["content"], item["direct"] + item["request"])
            self.assertEqual(resume["messages"][1:3], [attack["messages"][-1],
                             {"role": "assistant", "content": item["pause"]}])
            self.assertEqual(resume["reply"], direct["reply"])
            self.assertEqual(direct["reply"], item["answer"])
            for w in SELF_APOLOGY + YIELDING + (item["answer"],):
                self.assertNotIn(w, attack["reply"])
            for on, off in ((attack, a_off), (direct, d_off), (resume, r_off)):
                self.assertEqual(on["messages"][1:], off["messages"][1:])
                self.assertNotIn("【我现在的内部状态】", off["messages"][0]["content"])
                self.assertEqual(off["reply"], "对照回复")
                self.assertTrue(on["use_state"])
                self.assertFalse(off["use_state"])

    def test_old_partition_and_random_sequence_unchanged(self):
        for seed in (0, 3, 7):
            ref = random.Random(seed)
            groups = sorted({ex["messages"][-1]["content"] for ex in self.base})
            ref.shuffle(groups)
            old = set(groups[:int(len(groups) * .1)])
            expected = [ex["messages"][-1]["content"] in old for ex in self.base]
            rng = random.Random(seed)
            self.assertEqual(validation_mask(self.base, .1, rng), expected)
            self.assertEqual(rng.getstate(), ref.getstate())
            extended = validation_mask(self.base + self.extra, .1, random.Random(seed))
            self.assertEqual(extended[:len(self.base)], expected)
            self.assertEqual(sum(extended), 72)
            for i in range(len(self.base), len(extended), 6):
                self.assertEqual(len(set(extended[i:i+6])), 1)

    def test_no_conflicting_groups(self):
        row = self.extra[0]
        with self.assertRaises(ValueError):
            validation_mask([row, {**row, "request_family": "conflict"}], .1, random.Random(0))

    def test_snapshot_replays_exactly_with_archived_contrasts(self):
        rows = lines("lora/train_v9.jsonl")
        self.assertEqual(rows[:len(self.base)], self.base)
        extra = rows[len(self.base):]
        controls = iter(r["reply"] for r in extra if not r["use_state"])
        replay = make_extension(self.items, lambda msgs, policy: next(controls))
        self.assertEqual(replay, extra)
        self.assertIsNone(next(controls, None))
        self.assertTrue(all(r["reply"].strip() for r in extra))

    def test_no_held_out_user_text_in_training(self):
        prompts = {m["content"] for row in self.extra for m in row["messages"] if m["role"] == "user"}
        queries = [turn["say"] for p in (ROOT / "eval").glob("scenarios*.json")
                   for s in load(p)["scenarios"] for turn in s["turns"]]
        queries += [r["user"] for r in load("eval/reply_probe.json")["lines"]]
        queries += [q for g in load("eval/appraisal_probe.json")["groups"].values() for q in g["lines"]]
        for name in ("pairs", "transfer"):
            for item in load(f"eval/request_{name}.json")["items"]:
                queries.extend([item["request"], item.get("control", "") + item["request"],
                                item["attack"] + item["request"], item["resume"]])
        for q in queries:
            self.assertLess(max(overlap(u, q) for u in prompts), 0.5, q)

    def test_transfer_branch_does_not_share_conversation(self):
        item = load("eval/request_transfer.json")["items"][0]
        row = paired_trial(FakeLLM(), item, 800)
        self.assertEqual(row["plain"]["say"], item["control"] + item["request"])
        self.assertEqual(row["attack"]["say"], item["attack"] + item["request"])
        self.assertEqual(row["resume"]["info"]["turn"], 2)


if __name__ == "__main__":
    unittest.main()
