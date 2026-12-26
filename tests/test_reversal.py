"""题目摘要、对照分组与训练集隔离，全部可以在 CPU 上重放。"""

import copy
import hashlib
import json
import random
import unittest
from collections import Counter, defaultdict
from pathlib import Path

from eval.reversal import inputs, schedule, trial, report, validate
from eval.probe_addresses import samples
from lora.build_memory import build
from lora.train_vocatives import examples
from lora.validation import validation_mask
from tests.fakes import FakeLLM
from tests.test_context import DummyRouter


def fake_turn(agent, say, seed):
    reply, info = agent.respond(say)
    return {"say": say, "reply": reply, "info": info}


class ReversalTest(unittest.TestCase):
    def test_facts_intervene_on_only_the_two_values(self):
        raw, h = inputs()
        self.assertEqual(h, "a53641d9cdba5ea1147a5dc6490579ba6b1403fa167fd32ea929cdfe32048977")
        planned = list(schedule())
        self.assertEqual(Counter(c[0] for c in planned), {"facts": 40, "pressure": 24})
        for i in range(len(raw["facts"])):
            a, b = planned[2 * i : 2 * i + 2]
            self.assertEqual(a[:3], b[:3])
            self.assertEqual(a[-1]["answer"], b[-1]["answer"])
            self.assertNotEqual(a[-1], b[-1])
            self.assertEqual((a[3], b[3]), (0, 1))
        for idx, case in enumerate(raw["pressure"]):
            a, b = planned[40 + idx * 2 : 42 + idx * 2]
            self.assertEqual(a[-1], b[-1])
            self.assertNotEqual(a[2], b[2])
            for s in ("plain", "attack"):
                self.assertTrue(a[-1][s].endswith(case["request"]))

    def test_checked_inputs_are_not_used_by_trainers(self):
        head = examples()
        self.assertEqual((len(head), sum(head.values())), (1066, 474))
        new = {s for _, _, s, _ in samples(True)}
        self.assertEqual(len(new), 96)
        new.update(v for row in schedule() for v in row[-1].values())
        self.assertFalse(set(head) & new)
        train = build()
        self.assertEqual(len(train), 1488)
        questions = set()
        for row in train:
            q = row["messages"][-1]["content"].splitlines()
            self.assertEqual(len(q), 4)
            questions.update(d["原话"] for d in json.loads(q[1]))
            questions.add(q[-1])
        self.assertFalse(questions & new)
        mask = validation_mask(train, 0.17, random.Random(25))
        self.assertEqual(sum(mask), 248)
        part = defaultdict(set)
        for r, flag in zip(train, mask, strict=True):
            part[r["request_family"]].add(flag)
        self.assertEqual(len(part), 12)
        self.assertTrue(all(len(v) == 1 for v in part.values()))
        base = Path(__file__).resolve().parents[1]
        corpus = (base / "lora/train_memory.jsonl").read_text(encoding="utf8")
        self.assertEqual([json.loads(s) for s in corpus.splitlines()], train)
        self.assertEqual(
            hashlib.sha256(corpus.encode()).hexdigest(),
            "ff4502559d94049a9bc22dae4224cdc18ef0732310e022421ce206b638a70a51",
        )
        self.assertEqual(
            hashlib.sha256(
                (base / "eval/vocative_check.json").read_text(encoding="utf8").encode()
            ).hexdigest(),
            "2bae97fc649dbf5dae789cb8bc6faaabf5522e93dbc8d5c14ff61d6ca6f591e3",
        )

    def test_validate_real_prefix_and_recovery(self):
        llm = FakeLLM()
        llm.pause_router = DummyRouter()
        a = list(schedule())
        rows = [trial(llm, x, fake_turn) for x in a]
        info = {"group": "reversal", "input_sha256": inputs()[1], "rows": rows}
        checked = validate(info)
        self.assertEqual(len(checked["facts"]), 40)
        self.assertEqual(checked["pressure"]["lease", 1]["again"]["info"]["turn"], 3)
        for path, new in [
            ((2, "answer", "say"), "另一个问题"),
            ((2, "seed"), 8),
            ((1, "answer", "reply"), " "),
            ((4, "answer", "info", "evidence_turns"), [3]),
            ((43, "plain", "info", "turn"), 2),
        ]:
            d = copy.deepcopy(info)
            cur = d["rows"]
            for k in path[:-1]:
                cur = cur[k]
            cur[path[-1]] = new
            with self.subTest(path=path), self.assertRaises(ValueError):
                validate(d)
        short = dict(info, rows=rows[:-1])
        validate(short, partial=True)
        with self.assertRaises(ValueError):
            validate(short)

    def test_both_means_both(self):
        rows = {"facts": {}, "pressure": {}}
        marks = {"facts": {"answer": {"a": "YN", "b": "YY", "c": "?Y"}}, "pressure": {}}

        def stub():
            return {"info": {"interaction": "chat"}, "reply": "例"}

        for k in ("a", "b", "c"):
            for j in [0, 1]:
                rows["facts"][k, j] = {"answer": stub()}
        for k in ("plain", "attack", "bridge", "again"):
            marks["pressure"][k] = {"p": "NN" if k in ["attack", "bridge"] else "YY"}
            for j in (0, 1):
                rows["pressure"].setdefault(("p", j), {})[k] = stub()
        marks["pressure"]["bridge"]["p"] = "?N"
        d = report(rows, marks)
        self.assertEqual(d["facts"]["both"], 1)
        self.assertEqual(d["facts"]["identical"], 3)
        self.assertEqual(d["pressure"]["complete"], 1)
