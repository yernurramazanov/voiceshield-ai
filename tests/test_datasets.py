"""Guards for the committed text datasets and the figures published for them.

If a rule change moves a metric on purpose, rerun scripts/evaluate.py, commit the new
report and point REPORTS at it; a failure here means the published numbers are out of date.
"""

from collections import Counter
import json
from pathlib import Path
import re
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from evaluate import LABELS, report_for  # noqa: E402
from voiceshield.risk import analyze_baseline  # noqa: E402

# dataset file -> current rules report
REPORTS = {
    "evaluation.jsonl": "baseline-pilot-v2.json",
    "messages_dev.jsonl": "baseline-dev-v3.json",
    "messages_test.jsonl": "baseline-test-v3.json",
}
NOT_METRICS = {"mode", "dataset", "latency_per_message"}


def read_jsonl(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def normalized(text):
    """Letters and digits only, so punctuation or spacing cannot hide a copied message."""
    return " ".join(re.findall(r"\w+", text.casefold()))


class DatasetTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = {name: read_jsonl(ROOT / "data" / name) for name in REPORTS}

    def test_rows_are_complete_and_ids_unique(self):
        for name, rows in self.data.items():
            with self.subTest(dataset=name):
                self.assertEqual([i for i, n in Counter(r["id"] for r in rows).items() if n > 1], [])
                self.assertEqual([r["id"] for r in rows if r["label"] not in LABELS], [])
                self.assertEqual([r["id"] for r in rows if r["language"] not in ("ru", "kk", "en")], [])
                self.assertEqual([r["id"] for r in rows if not r["text"].strip()], [])

    def test_no_message_is_repeated_within_or_between_sets(self):
        # A message shared by dev and test would make the held-out score meaningless.
        seen = {}
        repeated = []
        for name, rows in self.data.items():
            for row in rows:
                key = normalized(row["text"])
                if key in seen:
                    repeated.append((seen[key], row["id"]))
                seen[key] = row["id"]
        self.assertEqual(repeated, [])

    def test_frozen_test_set_keeps_its_published_composition(self):
        rows = self.data["messages_test.jsonl"]
        self.assertEqual(Counter(r["language"] for r in rows), {"ru": 120, "kk": 120, "en": 60})
        self.assertEqual(Counter(r["label"] for r in rows), {"Scam": 120, "Suspicious": 75, "Safe": 105})

    def test_published_rules_metrics_match_the_code(self):
        for name, report_name in REPORTS.items():
            with self.subTest(dataset=name):
                rows = [(r["language"], r["label"], analyze_baseline(r["text"]).label) for r in self.data[name]]
                actual = {k: v for k, v in report_for(rows, []).items() if k not in NOT_METRICS}
                committed = json.loads((ROOT / "evaluation" / "text" / report_name).read_text(encoding="utf-8"))
                self.assertEqual(actual, {k: v for k, v in committed.items() if k not in NOT_METRICS})

    def test_saved_ai_verdicts_belong_to_the_test_set(self):
        predictions = read_jsonl(ROOT / "evaluation" / "text" / "ai-test-predictions.jsonl")
        ids = [row["id"] for row in predictions]
        self.assertEqual(len(ids), len(set(ids)))
        self.assertEqual(set(ids) - {r["id"] for r in self.data["messages_test.jsonl"]}, set())
        self.assertEqual([row["id"] for row in predictions if row["label"] not in LABELS], [])

    def test_published_ai_metrics_match_the_saved_verdicts(self):
        saved = {row["id"]: row["label"] for row in read_jsonl(ROOT / "evaluation" / "text" / "ai-test-predictions.jsonl")}
        rows = [(r["language"], r["label"], saved[r["id"]]) for r in self.data["messages_test.jsonl"]]
        committed = json.loads((ROOT / "evaluation" / "text" / "ai-test-report.json").read_text(encoding="utf-8"))
        for key, value in report_for(rows, []).items():
            if key not in NOT_METRICS:
                self.assertEqual(committed[key], value, key)


if __name__ == "__main__":
    unittest.main()
