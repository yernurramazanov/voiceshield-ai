from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from voiceshield.ai import analyze  # noqa: E402
from voiceshield.config import load_local_env  # noqa: E402

LABELS = ("Safe", "Suspicious", "Scam")


def score(rows: list[tuple[str, str]]) -> dict[str, object]:
    total = len(rows)
    correct = sum(expected == predicted for expected, predicted in rows)
    per_class: dict[str, dict[str, float | int]] = {}
    f1s = []
    precisions = []
    recalls = []
    for label in LABELS:
        tp = sum(expected == label and predicted == label for expected, predicted in rows)
        fp = sum(expected != label and predicted == label for expected, predicted in rows)
        fn = sum(expected == label and predicted != label for expected, predicted in rows)
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        per_class[label] = {"precision": round(precision, 3), "recall": round(recall, 3), "f1": round(f1, 3), "support": tp + fn}
        precisions.append(precision)
        recalls.append(recall)
        f1s.append(f1)
    return {
        "examples": total,
        "accuracy": round(correct / total, 3) if total else 0.0,
        "macro_precision": round(sum(precisions) / len(LABELS), 3),
        "macro_recall": round(sum(recalls) / len(LABELS), 3),
        "macro_f1": round(sum(f1s) / len(LABELS), 3),
        "per_class": per_class,
        "confusion": {actual: dict(Counter(pred for expected, pred in rows if expected == actual)) for actual in LABELS},
    }


def main() -> int:
    load_local_env(ROOT / ".env")
    parser = argparse.ArgumentParser(description="Evaluate VoiceShield on the fixed labeled set")
    parser.add_argument("--mode", choices=("baseline", "ai", "compare"), default="baseline")
    parser.add_argument("--data", type=Path, default=ROOT / "data" / "evaluation.jsonl")
    parser.add_argument("--limit", type=int, default=0, help="Evaluate only the first N examples (useful for API smoke checks)")
    args = parser.parse_args()
    examples = [json.loads(line) for line in args.data.read_text(encoding="utf-8").splitlines() if line.strip()]
    if args.limit:
        examples = examples[: args.limit]
    baseline_results: list[tuple[str, str]] = []
    ai_results: list[tuple[str, str]] = []
    ai_models: set[str] = set()
    for index, example in enumerate(examples, start=1):
        expected = example.get("label")
        text = example.get("text")
        if expected not in LABELS or not isinstance(text, str) or not text.strip():
            raise ValueError(f"Invalid example at row {index}: expected a known label and non-empty text")
        baseline = analyze(text)
        baseline_results.append((expected, baseline.label))
        if args.mode in ("ai", "compare"):
            ai_result = analyze(text, use_ai=True)
            ai_results.append((expected, ai_result.label))
            if ai_result.model:
                ai_models.add(ai_result.model)
        print(f"[{index}/{len(examples)}] complete", file=sys.stderr)
    report: dict[str, object] = {
        "mode": args.mode,
        "dataset": str(args.data.relative_to(ROOT)) if args.data.is_relative_to(ROOT) else str(args.data),
    }
    if args.mode == "baseline":
        report.update(score(baseline_results))
    elif args.mode == "ai":
        report.update(score(ai_results))
        report["ai_models"] = sorted(ai_models)
    else:
        baseline_metrics = score(baseline_results)
        ai_metrics = score(ai_results)
        report["baseline"] = baseline_metrics
        report["ai"] = ai_metrics
        report["ai_models"] = sorted(ai_models)
        report["delta_ai_minus_baseline"] = {
            metric: round(float(ai_metrics[metric]) - float(baseline_metrics[metric]), 3)
            for metric in ("accuracy", "macro_precision", "macro_recall", "macro_f1")
        }
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
