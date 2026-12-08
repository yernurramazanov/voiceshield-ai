import sys
import json
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import evaluate  # noqa: E402
from evaluate import score  # noqa: E402
from voiceshield.risk import Analysis  # noqa: E402


class EvaluationTests(unittest.TestCase):
    def test_reports_accuracy_and_per_class_recall(self):
        metrics = score([("Safe", "Safe"), ("Suspicious", "Scam"), ("Scam", "Scam")])
        self.assertEqual(metrics["accuracy"], 0.667)
        self.assertEqual(metrics["per_class"]["Suspicious"]["recall"], 0.0)
        self.assertEqual(metrics["examples"], 3)

    def test_safety_rates_count_any_warning_on_safe_and_scam(self):
        rows = [("Safe", "Safe"), ("Safe", "Suspicious"), ("Scam", "Suspicious"), ("Scam", "Scam"), ("Scam", "Safe")]
        rates = evaluate.safety_rates(rows)
        self.assertEqual(rates["false_alarm_rate"], 0.5)
        self.assertEqual(rates["scam_warning_rate"], 0.667)
        self.assertEqual(rates["scam_exact_recall"], 0.333)
        self.assertIsNone(evaluate.safety_rates([("Suspicious", "Safe")])["false_alarm_rate"])

    def test_by_language_splits_metrics(self):
        result = evaluate.by_language([("ru", "Safe", "Scam"), ("kk", "Safe", "Safe")])
        self.assertEqual(result["ru"]["false_alarm_rate"], 1.0)
        self.assertEqual(result["kk"]["accuracy"], 1.0)

    def test_compare_mode_scores_both_systems_on_the_same_examples(self):
        examples = [
            {"text": "message one", "label": "Safe"},
            {"text": "message two", "label": "Scam"},
        ]
        baseline = [Analysis("Safe", 0.9, (), "verify"), Analysis("Suspicious", 0.6, (), "verify")]
        ai = [
            Analysis("Safe", 0.8, (), "verify", source="llm+rules", model="free-model-a"),
            Analysis("Scam", 0.9, (), "verify", source="llm+rules", model="free-model-b"),
        ]
        with tempfile.TemporaryDirectory() as tmp:
            data = Path(tmp) / "examples.jsonl"
            data.write_text("".join(json.dumps(row) + "\n" for row in examples), encoding="utf-8")
            output = StringIO()
            errors = StringIO()
            with patch.object(sys, "argv", ["evaluate.py", "--mode", "compare", "--data", str(data)]), \
                    patch.object(evaluate, "analyze", side_effect=[baseline[0], ai[0], baseline[1], ai[1]]) as analyze_mock, \
                    redirect_stdout(output), redirect_stderr(errors):
                self.assertEqual(evaluate.main(), 0)

        report = json.loads(output.getvalue())
        self.assertEqual(analyze_mock.call_count, 4)
        self.assertEqual(report["baseline"]["accuracy"], 0.5)
        self.assertEqual(report["ai"]["accuracy"], 1.0)
        self.assertEqual(report["delta_ai_minus_baseline"]["accuracy"], 0.5)
        self.assertEqual(report["ai_models"], ["free-model-a", "free-model-b"])

    def test_cached_ai_run_stops_on_quota_and_resumes(self):
        examples = [{"id": f"m{i}", "language": "en", "text": f"message {i}", "label": "Safe"} for i in range(3)]

        def run(ai_side_effect):
            output = StringIO()
            argv = ["evaluate.py", "--mode", "ai", "--data", str(data), "--predictions", str(cache)]

            def fake(text, use_ai=False):
                if not use_ai:
                    return Analysis("Safe", 0.9, (), "verify")
                return ai_side_effect(text)

            with patch.object(sys, "argv", argv), patch.object(evaluate, "analyze", side_effect=fake), \
                    redirect_stdout(output), redirect_stderr(StringIO()):
                code = evaluate.main()
            return code, json.loads(output.getvalue())

        calls = []

        def quota_after_one(text):
            if calls:
                raise RuntimeError("AI provider returned HTTP 429")
            calls.append(text)
            return Analysis("Safe", 0.8, (), "verify", source="llm+rules", model="free-model")

        with tempfile.TemporaryDirectory() as tmp:
            data = Path(tmp) / "examples.jsonl"
            cache = Path(tmp) / "ai.jsonl"
            data.write_text("".join(json.dumps(row) + "\n" for row in examples), encoding="utf-8")
            code, report = run(quota_after_one)
            self.assertEqual(code, 2)  # stopped, not silently scored with the rules fallback
            self.assertEqual((report["completed"], report["stopped_by"]), (1, "AI provider returned HTTP 429"))

            code, report = run(lambda text: Analysis("Suspicious", 0.8, (), "verify", source="llm+rules", model="free-model"))
            self.assertEqual(code, 0)
            self.assertEqual((report["completed"], report["new_requests"]), (3, 2))  # the cached verdict was not requested again
            self.assertEqual(report["baseline_same_rows"]["accuracy"], 1.0)


if __name__ == "__main__":
    unittest.main()
