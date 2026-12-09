from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path
import statistics
import sys
import time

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
        **safety_rates(rows),
        "per_class": per_class,
        "confusion": {actual: dict(Counter(pred for expected, pred in rows if expected == actual)) for actual in LABELS},
    }


def _rate(hits: int, total: int) -> float | None:
    return round(hits / total, 3) if total else None


def safety_rates(rows: list[tuple[str, str]]) -> dict[str, float | None]:
    """User-facing rates: how often Safe messages raise any warning, and how often scams are caught."""
    safe = [p for e, p in rows if e == "Safe"]
    scam = [p for e, p in rows if e == "Scam"]
    return {
        "false_alarm_rate": _rate(sum(p != "Safe" for p in safe), len(safe)),
        "scam_warning_rate": _rate(sum(p != "Safe" for p in scam), len(scam)),
        "scam_exact_recall": _rate(sum(p == "Scam" for p in scam), len(scam)),
    }


def by_language(rows: list[tuple[str, str, str]]) -> dict[str, dict[str, object]]:
    groups: dict[str, list[tuple[str, str]]] = defaultdict(list)
    for language, expected, predicted in rows:
        groups[language].append((expected, predicted))
    result = {}
    for language, items in sorted(groups.items()):
        metrics = score(items)
        result[language] = {k: metrics[k] for k in ("examples", "accuracy", "macro_f1", "false_alarm_rate", "scam_warning_rate")}
    return result


def latency(seconds: list[float]) -> dict[str, float]:
    if not seconds:
        return {}
    ordered = sorted(seconds)
    p95 = ordered[min(len(ordered) - 1, round(0.95 * (len(ordered) - 1)))]
    return {"median_ms": round(statistics.median(ordered) * 1000, 1), "p95_ms": round(p95 * 1000, 1), "max_ms": round(ordered[-1] * 1000, 1)}


def report_for(rows: list[tuple[str, str, str]], seconds: list[float]) -> dict[str, object]:
    metrics = score([(e, p) for _, e, p in rows])
    metrics["by_language"] = by_language(rows)
    metrics["latency_per_message"] = latency(seconds)
    return metrics


def run_cached_ai(examples: list[dict], args: argparse.Namespace) -> int:
    """AI verdicts are cached per example id (synthetic test data only) so the run survives quota limits."""
    cache: dict[str, dict] = {}
    if args.predictions.exists():
        for line in args.predictions.read_text(encoding="utf-8").splitlines():
            if line.strip():
                row = json.loads(line)
                cache[row["id"]] = row
    made = 0
    stopped = None
    with args.predictions.open("a", encoding="utf-8") as out:
        # fixed mixed order (hash of the id), so a partial run covers all languages and labels
        for example in sorted(examples, key=lambda e: hashlib.sha256(e["id"].encode()).hexdigest()):
            if example["id"] in cache:
                continue
            if args.batch is not None and made >= args.batch:
                break
            started = time.perf_counter()
            try:
                result = analyze(example["text"], use_ai=True)
            except RuntimeError as exc:  # quota, network or unparsable answer: stop, keep what we have
                stopped = str(exc)
                break
            made += 1
            row = {"id": example["id"], "label": result.label, "model": result.model, "seconds": round(time.perf_counter() - started, 3)}
            cache[row["id"]] = row
            out.write(json.dumps(row, ensure_ascii=False) + "\n")
            out.flush()
            print(f"[{len(cache)}/{len(examples)}] {row['label']}", file=sys.stderr)
    done = [e for e in examples if e["id"] in cache]
    report: dict[str, object] = {"mode": "ai", "dataset": str(args.data.relative_to(ROOT)) if args.data.is_relative_to(ROOT) else str(args.data),
                                 "completed": len(done), "total": len(examples), "new_requests": made}
    if stopped:
        report["stopped_by"] = stopped
    if done:
        rows = [(e.get("language") or "unknown", e["label"], cache[e["id"]]["label"]) for e in done]
        report.update(report_for(rows, [cache[e["id"]]["seconds"] for e in done]))
        report["ai_models"] = sorted({cache[e["id"]]["model"] for e in done if cache[e["id"]].get("model")})
        base = [(e.get("language") or "unknown", e["label"], analyze(e["text"]).label) for e in done]
        report["baseline_same_rows"] = {k: v for k, v in report_for(base, [0.0] * len(base)).items() if k != "latency_per_message"}
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0 if not stopped else 2


def main() -> int:
    load_local_env(ROOT / ".env")
    parser = argparse.ArgumentParser(description="Evaluate VoiceShield on the fixed labeled set")
    parser.add_argument("--mode", choices=("baseline", "ai", "compare"), default="baseline")
    parser.add_argument("--data", type=Path, default=ROOT / "data" / "evaluation.jsonl")
    parser.add_argument("--limit", type=int, default=0, help="Evaluate only the first N examples (useful for API smoke checks)")
    parser.add_argument("--predictions", type=Path, help="AI mode: JSONL cache of AI verdicts by example id; reruns skip cached rows, so a large set can be run in daily batches")
    parser.add_argument("--batch", type=int, default=None, help="With --predictions: make at most N new AI requests in this run (0 = only report the cached ones)")
    args = parser.parse_args()
    examples = [json.loads(line) for line in args.data.read_text(encoding="utf-8").splitlines() if line.strip()]
    if args.limit:
        examples = examples[: args.limit]
    if args.predictions:
        if args.mode != "ai":
            parser.error("--predictions works with --mode ai")
        return run_cached_ai(examples, args)
    baseline_results: list[tuple[str, str, str]] = []
    ai_results: list[tuple[str, str, str]] = []
    baseline_seconds: list[float] = []
    ai_seconds: list[float] = []
    ai_models: set[str] = set()
    for index, example in enumerate(examples, start=1):
        expected = example.get("label")
        text = example.get("text")
        language = example.get("language") or "unknown"
        if expected not in LABELS or not isinstance(text, str) or not text.strip():
            raise ValueError(f"Invalid example at row {index}: expected a known label and non-empty text")
        started = time.perf_counter()
        baseline = analyze(text)
        baseline_seconds.append(time.perf_counter() - started)
        baseline_results.append((language, expected, baseline.label))
        if args.mode in ("ai", "compare"):
            started = time.perf_counter()
            ai_result = analyze(text, use_ai=True)
            ai_seconds.append(time.perf_counter() - started)
            ai_results.append((language, expected, ai_result.label))
            if ai_result.model:
                ai_models.add(ai_result.model)
        print(f"[{index}/{len(examples)}] complete", file=sys.stderr)
    report: dict[str, object] = {
        "mode": args.mode,
        "dataset": str(args.data.relative_to(ROOT)) if args.data.is_relative_to(ROOT) else str(args.data),
    }
    if args.mode == "baseline":
        report.update(report_for(baseline_results, baseline_seconds))
    elif args.mode == "ai":
        report.update(report_for(ai_results, ai_seconds))
        report["ai_models"] = sorted(ai_models)
    else:
        baseline_metrics = report_for(baseline_results, baseline_seconds)
        ai_metrics = report_for(ai_results, ai_seconds)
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
