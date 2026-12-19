"""Choose the voice model's "not sure" band on the dev split and report its effect.

  python scripts/voice_uncertain_band.py --output evaluation/audio/uncertain-band-report.json

The synthetic threshold stays frozen. Scores in [low, threshold) get "not sure" instead of
"more human-like". Rule fixed before looking at scores: `low` is the smallest multiple of 0.01 that
puts at most 10% of real dev clips into the band. The test split and the MLAAD clips are only
reported, never used to choose `low`. The MLAAD clips are the modern-TTS features cached by
scripts/mlaad_experiment.py (its "train" systems; the bot's current head never saw them).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]

from train_voice_model import FEATURES, MANIFEST, load_rows, to_arrays  # noqa: E402
from voiceshield.voice_model import TeamVoiceDetector  # noqa: E402

MAX_REAL_IN_BAND = 0.10


def shares(scores, low: float, threshold: float) -> dict[str, float]:
    scores = np.asarray(scores)
    return {
        "clips": len(scores),
        "synthetic": round(float((scores >= threshold).mean()), 4),
        "not_sure": round(float(((scores >= low) & (scores < threshold)).mean()), 4),
        "human_like": round(float((scores < low).mean()), 4),
    }


def choose_low(real_scores, threshold: float) -> float:
    real_scores = np.asarray(real_scores)
    for step in range(int(threshold * 100) + 1):
        low = step / 100
        if ((real_scores >= low) & (real_scores < threshold)).mean() <= MAX_REAL_IN_BAND:
            return low
    return threshold


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--mlaad", type=Path, default=ROOT / "data/features/mlaad-features.npz")
    args = parser.parse_args()
    detector = TeamVoiceDetector(encoder=object())
    threshold = detector.head["threshold"]
    rows = load_rows(MANIFEST)
    with np.load(FEATURES) as data:
        cached = {key: data[key] for key in data.files}
    groups = {}
    for split in ("dev", "test"):
        part = [r for r in rows if r["split"] == split]
        x, y = to_arrays(part, cached)
        scores = np.array([round(detector.probability(f), 4) for f in x])
        groups[f"{split}_real"], groups[f"{split}_synthetic"] = scores[y == 0], scores[y == 1]
        for language in ("ru", "kk", "en"):
            mask = np.array([r["language"] == language for r in part]) & (y == 0)
            groups[f"{split}_real_{language}"] = scores[mask]
    if args.mlaad.exists():
        with np.load(args.mlaad) as data:
            groups["mlaad_modern_tts"] = np.array([round(detector.probability(f), 4) for f in data["x"]])
    low = choose_low(groups["dev_real"], threshold)
    report = {
        "rule": "smallest low (step 0.01) with at most 10% of real dev clips in [low, threshold)",
        "low": low, "threshold": round(threshold, 4),
        "groups": {name: shares(scores, low, threshold) for name, scores in groups.items()},
    }
    text = json.dumps(report, ensure_ascii=False, indent=2)
    print(text)
    if args.output:
        args.output.write_text(text + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
