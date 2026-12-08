"""Train and evaluate the team's voice-authenticity model.

  python scripts/train_voice_model.py extract   # WavLM features for every manifest clip (cached)
  python scripts/train_voice_model.py train     # pick layer + C on dev, freeze, report on test

Protocol: the head is fitted on `train` only. The WavLM layer, the regularisation
strength and the decision threshold are chosen on `dev` (lowest EER; threshold at
the dev EER point). The `test` split is scored once with those frozen choices.
Reports contain aggregate numbers only, never sample IDs or paths.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from evaluate_audio import binary_metrics, discrete_eer  # noqa: E402
from voiceshield.audio import MAX_SECONDS, decode_to_float32  # noqa: E402
from voiceshield.voice_model import DEFAULT_HEAD, ENCODER_NAME, ENCODER_REVISION, TeamVoiceDetector, WavLMEncoder, window_features  # noqa: E402

MANIFEST = ROOT / "evaluation/audio/manifest.jsonl"
FEATURES = ROOT / "data/features/wavlm-base-plus-layer-means-4s.npz"
REPORT = ROOT / "evaluation/audio/team-model-report.json"
C_GRID = (0.001, 0.01, 0.1, 1.0)


def load_rows(manifest: Path) -> list[dict[str, str]]:
    return [json.loads(line) for line in manifest.read_text(encoding="utf-8").splitlines() if line.strip()]


def extract(manifest: Path, features: Path) -> None:
    rows = load_rows(manifest)
    cached: dict[str, np.ndarray] = {}
    if features.exists():
        with np.load(features) as data:
            cached = {key: data[key] for key in data.files}
    todo = [r for r in rows if r["sample_id"] not in cached]
    print(f"{len(rows)} clips, {len(todo)} to embed", flush=True)
    encoder = WavLMEncoder()
    started = time.perf_counter()
    for number, row in enumerate(todo, start=1):
        audio = (manifest.parent / row["path"]).read_bytes()
        # Same decode + conditioning path the bot uses for each 4-second window.
        cached[row["sample_id"]] = window_features(encoder, decode_to_float32(audio, MAX_SECONDS)).astype(np.float32)
        if number % 100 == 0 or number == len(todo):
            rate = (time.perf_counter() - started) / number
            print(f"  {number}/{len(todo)}  {rate:.2f} s/clip", flush=True)
            features.parent.mkdir(parents=True, exist_ok=True)
            np.savez(features, **cached)


def to_arrays(rows, cached):
    x = np.stack([cached[r["sample_id"]].astype(np.float32) for r in rows])
    y = np.array([r["label"] == "synthetic" for r in rows], dtype=int)
    return x, y


def fit(x_layer, y, c):
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler

    scaler = StandardScaler().fit(x_layer)
    model = LogisticRegression(C=c, max_iter=5000, class_weight="balanced").fit(scaler.transform(x_layer), y)
    return scaler, model


def labels(y) -> list[str]:
    return ["synthetic" if v else "real" for v in y]


def breakdown(rows, scores, threshold) -> dict[str, object]:
    """Per-language EER/accuracy and per-source detection or false-alarm rates."""
    by_language = defaultdict(list)
    by_source = defaultdict(list)
    for row, score in zip(rows, scores):
        by_language[row["language"]].append((row["label"], score))
        by_source[row.get("generator_group_id") or row["source"]].append((row["label"], score))
    languages = {}
    for language, items in sorted(by_language.items()):
        actual = [a for a, _ in items]
        predicted = ["synthetic" if s >= threshold else "real" for _, s in items]
        languages[language] = {
            "clips": len(items),
            "accuracy": round(binary_metrics(actual, predicted)["accuracy"], 4),
            "eer": round(discrete_eer(actual, [s for _, s in items])["discrete_eer"], 4),
        }
    sources = {}
    for source, items in sorted(by_source.items()):
        flagged = sum(s >= threshold for _, s in items) / len(items)
        kind = "detection_rate" if items[0][0] == "synthetic" else "false_alarm_rate"
        sources[source] = {"clips": len(items), kind: round(flagged, 4)}
    return {"by_language": languages, "by_source_or_generator": sources}


def rounded(metrics: dict) -> dict:
    return {k: (round(v, 4) if isinstance(v, float) else v) for k, v in metrics.items()}


def train(manifest: Path, features: Path, head_path: Path, report_path: Path) -> None:
    rows = load_rows(manifest)
    with np.load(features) as data:
        cached = {key: data[key] for key in data.files}
    split = {name: [r for r in rows if r["split"] == name] for name in ("train", "dev", "test")}
    x_train, y_train = to_arrays(split["train"], cached)
    x_dev, y_dev = to_arrays(split["dev"], cached)
    x_test, y_test = to_arrays(split["test"], cached)

    search = []
    for layer in range(x_train.shape[1]):
        for c in C_GRID:
            scaler, model = fit(x_train[:, layer], y_train, c)
            dev_scores = model.predict_proba(scaler.transform(x_dev[:, layer]))[:, 1]
            eer = discrete_eer(labels(y_dev), dev_scores.tolist())
            search.append({"layer": layer, "C": c, "dev_eer": eer["discrete_eer"], "threshold": eer["eer_threshold"]})
            print(f"layer {layer:2d} C={c:<6} dev EER {eer['discrete_eer']:.4f}", flush=True)
    best = min(search, key=lambda s: (s["dev_eer"], s["C"]))  # on a tie prefer stronger regularisation
    layer, c, threshold = best["layer"], best["C"], float(best["threshold"])
    scaler, model = fit(x_train[:, layer], y_train, c)

    head = {
        "encoder": ENCODER_NAME, "encoder_revision": ENCODER_REVISION, "layer": layer, "C": c,
        "threshold": threshold, "scaler_mean": scaler.mean_.tolist(), "scaler_scale": scaler.scale_.tolist(),
        "coef": model.coef_[0].tolist(), "intercept": float(model.intercept_[0]),
        "trained_on": "train split of evaluation/audio/manifest.jsonl (see evaluation/audio/DATASET.md)",
    }
    head_path.parent.mkdir(parents=True, exist_ok=True)
    head_path.write_text(json.dumps(head) + "\n", encoding="utf-8")

    # Score dev/test with the runtime head arithmetic. Features came from the bot's own
    # decode + conditioning path (window_features); each clip contributes its first 4-second window, as the bot scores a short message.
    detector = TeamVoiceDetector(head_path, encoder=object())
    results = {}
    for name, x, y, split_rows in (("dev", x_dev, y_dev, split["dev"]), ("test", x_test, y_test, split["test"])):
        scores = [round(detector.probability(features), 4) for features in x]  # rounded like the bot
        predicted = ["synthetic" if s >= threshold else "real" for s in scores]
        results[name] = {
            "clips": len(y), "label_counts": {"real": int((y == 0).sum()), "synthetic": int((y == 1).sum())},
            "metrics_at_frozen_threshold": rounded(binary_metrics(labels(y), predicted)),
            "eer": rounded(discrete_eer(labels(y), scores)),
            **breakdown(split_rows, scores, threshold),
        }

    report = {
        "model": "team WavLM-layer-mean + logistic regression",
        "encoder": f"{ENCODER_NAME}@{ENCODER_REVISION}",
        "selected": {"layer": layer, "C": c, "threshold": round(threshold, 6), "selection": "lowest dev EER"},
        "train_clips": len(y_train),
        "dev": results["dev"],
        "test": results["test"],
        "dev_search": search,
        "limitations": [
            "Test generators are unseen in training, but all synthetic speech comes from TTS/VC systems available to us; "
            "newer commercial voice clones may be harder.",
            "Real ru/kk speech is read FLEURS speech, not spontaneous phone or Telegram calls.",
            "A score is a warning signal, not proof of identity or authenticity.",
        ],
    }
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: report[k] for k in ("selected", "test")}, ensure_ascii=False, indent=2))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=("extract", "train"))
    parser.add_argument("--manifest", type=Path, default=MANIFEST)
    parser.add_argument("--features", type=Path, default=FEATURES)
    parser.add_argument("--head", type=Path, default=DEFAULT_HEAD)
    parser.add_argument("--report", type=Path, default=REPORT)
    args = parser.parse_args()
    if args.command == "extract":
        extract(args.manifest, args.features)
    else:
        train(args.manifest, args.features, args.head, args.report)
    return 0


if __name__ == "__main__":
    sys.exit(main())
