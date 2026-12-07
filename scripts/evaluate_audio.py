"""Evaluate the optional voice detector on a local, consented JSONL audio set.

The report contains aggregate metrics only. Audio paths and sample identifiers
are never copied to the output.
"""

from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import sys
import time

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPOSITORY_ROOT / "src"))

from voiceshield.voice_detector import (  # noqa: E402
    DECISION_THRESHOLD,
    MODEL_REVISION,
    MODEL_SHA256,
    VoiceAuthenticityDetector,
)

LABELS = ("real", "synthetic")
MAX_ENCODED_BYTES = 20_000_000


def load_manifest(path: Path, split: str) -> list[tuple[Path, str]]:
    """Load only rows in the requested split and validate labels and local paths."""
    rows: list[tuple[Path, str]] = []
    seen_ids: set[str] = set()
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except OSError as exc:
        raise ValueError(f"Cannot read the local audio manifest ({type(exc).__name__})") from None

    for line_number, line in enumerate(lines, start=1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            raise ValueError(f"Manifest line {line_number} is not valid JSON") from None
        if not isinstance(row, dict):
            raise ValueError(f"Manifest line {line_number} must be a JSON object")
        row_split = row.get("split")
        if row_split != split:
            continue
        sample_id = row.get("sample_id")
        label = row.get("label")
        audio_path = row.get("path")
        if not isinstance(sample_id, str) or not sample_id.strip():
            raise ValueError(f"Manifest line {line_number} needs a non-empty sample_id")
        if sample_id in seen_ids:
            raise ValueError(f"Manifest line {line_number} repeats a sample_id")
        seen_ids.add(sample_id)
        if label not in LABELS:
            raise ValueError(f"Manifest line {line_number} label must be 'real' or 'synthetic'")
        if not isinstance(audio_path, str) or not audio_path.strip():
            raise ValueError(f"Manifest line {line_number} needs a local path")
        resolved_path = (path.parent / audio_path).resolve()
        if not resolved_path.is_file():
            raise ValueError(f"Manifest line {line_number} audio file is missing")
        if resolved_path.stat().st_size > MAX_ENCODED_BYTES:
            raise ValueError(f"Manifest line {line_number} audio exceeds the 20 MB limit")
        rows.append((resolved_path, label))

    if not rows:
        raise ValueError(f"No samples found in the '{split}' split")
    counts = Counter(label for _, label in rows)
    missing = set(LABELS) - counts.keys()
    if missing:
        raise ValueError(f"The '{split}' split must contain both labels")
    return rows


def binary_metrics(actual: list[str], predicted: list[str]) -> dict[str, object]:
    tp = sum(a == "synthetic" and p == "synthetic" for a, p in zip(actual, predicted))
    tn = sum(a == "real" and p == "real" for a, p in zip(actual, predicted))
    fp = sum(a == "real" and p == "synthetic" for a, p in zip(actual, predicted))
    fn = sum(a == "synthetic" and p == "real" for a, p in zip(actual, predicted))
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    real_recall = tn / (tn + fp) if tn + fp else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    real_f1 = 2 * real_recall * (tn / (tn + fn) if tn + fn else 0.0) / (
        real_recall + (tn / (tn + fn) if tn + fn else 0.0)
    ) if real_recall + (tn / (tn + fn) if tn + fn else 0.0) else 0.0
    return {
        "accuracy": (tp + tn) / len(actual),
        "synthetic_precision": precision,
        "synthetic_recall": recall,
        "synthetic_f1": f1,
        "real_recall": real_recall,
        "macro_f1": (f1 + real_f1) / 2,
        "confusion_matrix": {
            "actual_real": {"predicted_real": tn, "predicted_synthetic": fp},
            "actual_synthetic": {"predicted_real": fn, "predicted_synthetic": tp},
        },
    }


def discrete_eer(actual: list[str], scores: list[float]) -> dict[str, float]:
    """Return the finite-sample threshold whose FPR and FNR are closest."""
    real_count = sum(label == "real" for label in actual)
    synthetic_count = sum(label == "synthetic" for label in actual)
    thresholds = [0.0, *sorted(set(scores)), 1.000001]
    candidates = []
    for threshold in thresholds:
        false_positive = sum(label == "real" and score >= threshold for label, score in zip(actual, scores))
        false_negative = sum(label == "synthetic" and score < threshold for label, score in zip(actual, scores))
        fpr = false_positive / real_count
        fnr = false_negative / synthetic_count
        candidates.append((abs(fpr - fnr), (fpr + fnr) / 2, threshold))
    _, eer, threshold = min(candidates)
    return {"discrete_eer": eer, "eer_threshold": threshold}


def evaluate(manifest: Path, split: str, model_path: Path | None = None) -> dict[str, object]:
    rows = load_manifest(manifest, split)
    detector = VoiceAuthenticityDetector(model_path=model_path)
    actual: list[str] = []
    predicted: list[str] = []
    scores: list[float] = []
    inference_seconds = 0.0
    for audio_path, label in rows:
        started = time.perf_counter()
        result = detector.analyze_telegram_audio(audio_path.read_bytes())
        inference_seconds += time.perf_counter() - started
        score = result.get("score")
        if not isinstance(score, (float, int)):
            raise ValueError("A sample produced no numeric score; check audio quality and speech content")
        score = float(score)
        actual.append(label)
        scores.append(score)
        predicted.append("synthetic" if score >= DECISION_THRESHOLD else "real")

    report: dict[str, object] = {
        "task": "voice_authenticity_signal",
        "split": split,
        "sample_count": len(rows),
        "label_counts": dict(Counter(actual)),
        "model_revision": MODEL_REVISION,
        "model_sha256": MODEL_SHA256,
        "decision_threshold": DECISION_THRESHOLD,
        "metrics_at_decision_threshold": binary_metrics(actual, predicted),
        "score_ranking_metric": discrete_eer(actual, scores),
        "mean_inference_seconds_per_clip": inference_seconds / len(rows),
        "limitations": [
            "This is a finite-sample estimate for the supplied split, not a population guarantee.",
            "Report whether speakers, source recordings, and generation systems were separated across splits.",
            "The third-party research model is not a team-trained model or proof of speaker identity.",
        ],
    }
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=REPOSITORY_ROOT / "evaluation/audio/manifest.jsonl")
    parser.add_argument("--split", default="test", help="Manifest split to evaluate (default: test)")
    parser.add_argument("--model", type=Path, help="Use an existing, checksum-pinned ONNX model file")
    parser.add_argument("--output", type=Path, help="Optional path for the aggregate JSON report")
    args = parser.parse_args()
    try:
        report = evaluate(args.manifest, args.split, args.model)
    except (OSError, RuntimeError, ValueError) as exc:
        parser.error(str(exc))
    rendered = json.dumps(report, ensure_ascii=False, indent=2)
    print(rendered)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
