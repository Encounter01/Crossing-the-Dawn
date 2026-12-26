"""固定新题，保护训练输入隔离和相同正文的语境试验。"""

import copy
import json
import unittest

from eval.address_panel import CONTEXTS, inputs, schedule, counts, validate
from eval.request_reading import HERE, read
from eval.reversal import inputs as trial_inputs, schedule as runs
from lora.build_bindings import build as bindings
from lora.build_memory import build as memory
from lora.train_vocatives import examples


class TrialDesign(unittest.TestCase):
    def test_independent_prompts_after_freeze(self):
        self.assertEqual(inputs()[1], "0746675ba7a0dad07ab196dbe5ba8149c9fce57fb5cddaee23f66efc2af66155")
        self.assertEqual(
            trial_inputs("balance")[1], "7bdad7b3f8974baa75a2d5736be300e34a2bef7c2d6f60b2b7311903d6699bc1"
        )
        prior = set(examples())
        for group in ("reversal", "exchange", "checkup"):
            prior.update(s for r in runs(group) for s in r[-1].values())
        for row in bindings() + memory():
            parts = row["messages"][-1]["content"].splitlines()
            prior.add(parts[-1])
            prior.update(x["原话"] for x in json.loads(parts[1]))
        current = {s for r in runs("balance") for s in r[-1].values()}
        self.assertFalse(prior & current)
        self.assertEqual(len(current), 106)
        prior.update(current)
        prior.update(t for rows in read(HERE / "vocative_check.json")["cases"].values() for t in rows)
        utterances = {s for *_, s in schedule()}
        self.assertEqual(len(utterances), 60)
        self.assertFalse(utterances & prior)

    def test_five_restarts_per_task(self):
        config, digest = inputs()
        cases = {row["id"]: row for row in config["cases"]}
        rows = []
        for i, (task, seed, kind, text) in enumerate(schedule()):
            self.assertEqual(kind, CONTEXTS[i % 5])
            self.assertEqual(seed, config["seed"] + i // 5)
            self.assertTrue(text.endswith(cases[task]["request"]))
            info = dict(
                turn=1,
                evidence_turns=[],
                reflected=False,
                templated=False,
                interaction="chat",
                attribution=dict(reason="whole", pause=False, selected=-0.1),
            )
            rows.append(dict(id=task, seed=seed, context=kind, say=text, reply="测试替身", info=info))
        data = dict(input_sha256=digest, rows=rows)
        self.assertEqual(len(validate(data)), 60)
        marks = {name: "NYYYY" for name in cases}
        self.assertEqual(counts(data, marks)["all_five"], 12)
        marks[next(iter(cases))] = "YYYYY"
        result = counts(data, marks)
        self.assertEqual(result["groups"]["direct"]["Y"], 1)
        self.assertEqual(result["all_five"], 11)
        marks[next(iter(cases))] = "N"
        with self.assertRaises(ValueError):
            counts(data, marks)
        partial = copy.deepcopy(data)
        partial["rows"].pop()
        validate(partial, partial=True)
        with self.assertRaises(ValueError):
            validate(partial)
        data["rows"][0]["info"]["attribution"]["pause"] = True
        with self.assertRaises(ValueError):
            validate(data)
