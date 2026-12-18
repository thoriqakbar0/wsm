"""Check the public experiment records without loading WSM or a model."""

import csv
import json
from pathlib import Path
from statistics import mean
import unittest


TRACES = Path(__file__).with_name("traces")
CASES = TRACES.parents[1] / "benchmark" / "javanese-public.json"


def record(name):
    return json.loads((TRACES / f"{name}.json").read_text(encoding="utf-8"))


class RecordTests(unittest.TestCase):
    def test_rollback(self):
        probe = record("probe")
        cases = probe["cases"]
        public = json.loads(CASES.read_text(encoding="utf-8"))
        self.assertEqual([c["prompt"] for c in cases[:8]], [c["prompt"] for c in public])
        self.assertEqual(len(cases), 14)
        self.assertEqual(sum(c["edited"] != c["baseline"] for c in cases), 7)
        self.assertTrue(all(c["restored"] == c["baseline"] for c in cases))

    def test_search_scores(self):
        with (TRACES / "search.csv").open(newline="") as file:
            original, *attempts = csv.DictReader(file)
        baseline = int(original["points"])
        self.assertEqual(baseline, 11)
        self.assertEqual(len(attempts), 100)
        for row in attempts:
            grades = ("meaning", "natural", "ngoko", "krama", "pairs")
            self.assertEqual(sum(int(row[k]) for k in grades), int(row["points"]))
            self.assertEqual(row["krama"], "0")
            self.assertEqual(row["restored"], "true")

        for method, average, above, below in [("fixed", 11.26, 15, 6), ("gepa", 11, 14, 16)]:
            scores = [int(row["points"]) for row in attempts if row["attempt"].startswith(method)]
            self.assertEqual((len(scores), mean(scores), max(scores)), (50, average, 14))
            self.assertEqual(sum(s > baseline for s in scores), above)
            self.assertEqual(sum(s < baseline for s in scores), below)

    def test_original_reply(self):
        trace, comparison = record("r8"), record("krama")
        public = json.loads(CASES.read_text(encoding="utf-8"))
        self.assertEqual(trace["prompt"], public[7]["prompt"])
        self.assertEqual(trace["reply"], record("meal")["original"]["reply"])
        self.assertEqual(trace["reply"], comparison["ordinary"]["R8"]["reply"])
        self.assertEqual(trace["token_text"], " aku")
        self.assertEqual(trace["alternative_text"], " ")
        self.assertAlmostEqual(trace["score_difference"], -1.706, places=3)

        self.assertIsNone(comparison["transfer"])
        self.assertTrue(comparison["skipped"])
        for key in comparison["targets"]:
            self.assertFalse(comparison["ordinary"][key]["register"])
            self.assertTrue(comparison["explicit"][key]["register"])
            self.assertFalse(comparison["explicit"][key]["natural"])

    def test_meal(self):
        meal = record("meal")
        vocab, stop = meal["vocabulary"], meal["stopping"]
        final = stop["final"]
        self.assertEqual(vocab["reply"].splitlines()[0], final["reply"])
        self.assertTrue(vocab["truncated"])
        self.assertEqual(len(set(vocab["rows"] + final["rows"])), 6)
        self.assertTrue(all(not attempt["passed"] for attempt in stop["failed_attempts"]))

        self.assertEqual(stop["final_tokens"][-1], stop["end_token"])
        self.assertEqual(len(stop["final_tokens"]), stop["step"] + 1)
        self.assertTrue(final["passed"])
        self.assertEqual(len(stop["controls"]), 4)
        self.assertTrue(all(control["unchanged_tokens"] for control in stop["controls"]))

    def test_spelling(self):
        trial = record("spelling")
        targets, controls = trial["cases"][:2], trial["cases"][2:]
        for case in targets:
            self.assertTrue(case["after"].startswith("Monggo"))
            self.assertNotEqual(case["after"], case["before"].replace("Mangga", "Monggo", 1))
        self.assertTrue(all(case["before"] == case["after"] for case in controls))
        self.assertTrue(trial["preserved"])
        self.assertFalse(trial["exact"])
        self.assertFalse(trial["passed"])
