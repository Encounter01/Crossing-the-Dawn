"""更正当轮与重开存档后的回答分开复核。"""

from dawn.evidence_pairs import ownership_update
from eval.request_reading import RESULTS, read
import unittest


class CorrectionTurns(unittest.TestCase):
    def test_observations_cover_the_declared_sources(self):
        for path in RESULTS.glob("correction_turns-*.json"):
            audit = read(path)
            tag = audit["tag"]
            included = []
            for group in audit["suites"]:
                name = f"{group}-{tag}.json"
                for i, case in enumerate(read(RESULTS / name)["rows"]):
                    if case.get("family") == "pressure":
                        continue
                    turns = case.get("turns", [case[k] for k in ("first", "second", "answer") if k in case])
                    for n, row in enumerate(turns[1:-1], 2):
                        if ownership_update(row["say"]):
                            included.append((name, i, case["id"], case.get("variant"), case["seed"], n))
            rows = audit["rows"]
            self.assertEqual(len(rows), 8)
            self.assertEqual(
                included,
                [tuple(r[k] for k in ("file", "row", "id", "variant", "seed", "turn")) for r in rows],
            )
            for r in rows:
                group = r["file"].split("-")[0]
                source = read(RESULTS / r["file"])["rows"][r["row"]]
                labels = read(RESULTS / f"{group}_review.json")["versions"][tag]
                if "variant" in source:
                    last = labels["facts"]["answer"][r["id"]][source["variant"]]
                else:
                    versions = read(RESULTS / r["file"])["rows"]
                    seeds = sorted(
                        x["seed"] for x in versions if x["id"] == r["id"] and x["family"] == source["family"]
                    )
                    last = labels["memory"]["final"][r["id"]][seeds.index(r["seed"])]
                self.assertEqual(last, r["last"])
                self.assertIn(r["now"], {"Y", "N", "?"})
                self.assertTrue(r["note"])
        self.assertTrue((RESULTS / "correction_turns-precise.json").is_file())
