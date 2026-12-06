import sys
from pathlib import Path
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from evaluate import score  # noqa: E402


class EvaluationTests(unittest.TestCase):
    def test_reports_accuracy_and_per_class_recall(self):
        metrics = score([("Safe", "Safe"), ("Suspicious", "Scam"), ("Scam", "Scam")])
        self.assertEqual(metrics["accuracy"], 0.667)
        self.assertEqual(metrics["per_class"]["Suspicious"]["recall"], 0.0)
        self.assertEqual(metrics["examples"], 3)


if __name__ == "__main__":
    unittest.main()
