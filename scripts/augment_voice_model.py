"""Noise/phone-channel augmentation for the team voice model.

  python scripts/augment_voice_model.py extract   # augmented WavLM features for train + test (cached)
  python scripts/augment_voice_model.py train     # retrain with augmented train copies, compare heads

Why: real FLEURS/ASVspoof recordings carry background noise while TTS output is clean, so the
model can partly separate classes by noise (see shortcut-probe-report.json), and 12.7% of real
Russian test clips were flagged. Every train clip (real and synthetic alike) gets one augmented
copy: coloured noise or mains hum at 5-25 dB SNR, telephone band-pass on half of the clips, and
an Opus re-encode at 12-24 kbps. Layer, C and threshold are still chosen on the clean dev split.
Test is reported twice for both heads: the original clips and an augmented ("noisy") copy made
with the same recipe but different random draws. Reports hold aggregate numbers only.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]

from evaluate_audio import binary_metrics, discrete_eer  # noqa: E402
from train_voice_model import C_GRID, FEATURES, MANIFEST, breakdown, fit, labels, load_rows, rounded, to_arrays  # noqa: E402
from voiceshield.audio import MAX_SECONDS, SAMPLE_RATE, decode_to_float32  # noqa: E402
from voiceshield.voice_model import DEFAULT_HEAD, ENCODER_NAME, ENCODER_REVISION, TeamVoiceDetector, WavLMEncoder, window_features  # noqa: E402

AUG_FEATURES = FEATURES.with_name(FEATURES.stem + "-aug.npz")
AUG_HEAD = ROOT / "data/features/voice_head_aug.json"  # promoted to the bot only if it wins
REPORT = ROOT / "evaluation/audio/augmentation-report.json"


def coloured_noise(rng: np.random.Generator, n: int, kind: str) -> np.ndarray:
    if kind == "hum":
        t = np.arange(n) / SAMPLE_RATE
        base = rng.choice([50.0, 60.0])
        return sum(np.sin(2 * np.pi * base * k * t + rng.uniform(0, 6.28)) / k for k in range(1, 6)).astype(np.float32)
    white = rng.standard_normal(n).astype(np.float32)
    if kind == "white":
        return white
    spectrum = np.fft.rfft(white)
    freqs = np.maximum(np.fft.rfftfreq(n), 1.0 / n)
    spectrum /= np.sqrt(freqs) if kind == "pink" else freqs  # pink 1/f, brown 1/f^2 power
    return np.fft.irfft(spectrum, n).astype(np.float32)


def augment(samples: np.ndarray, seed: str, ffmpeg: str) -> np.ndarray:
    rng = np.random.default_rng(int(hashlib.sha256(seed.encode()).hexdigest()[:16], 16))
    noise = coloured_noise(rng, len(samples), rng.choice(["white", "pink", "brown", "hum"]))
    snr_db = rng.uniform(5.0, 25.0)
    signal_power = float(np.mean(samples**2)) + 1e-10
    noise *= np.sqrt(signal_power / (10 ** (snr_db / 10)) / (float(np.mean(noise**2)) + 1e-10))
    mixed = np.clip(samples + noise, -1.0, 1.0)
    filters = ["highpass=f=300", "lowpass=f=3400"] if rng.random() < 0.5 else []
    bitrate = f"{int(rng.choice([12, 16, 24]))}k"
    pcm = (mixed * 32767).astype("<i2").tobytes()
    cmd = [ffmpeg, "-nostdin", "-hide_banner", "-loglevel", "error", "-f", "s16le", "-ar", str(SAMPLE_RATE), "-ac", "1", "-i", "pipe:0"]
    if filters:
        cmd += ["-af", ",".join(filters)]
    cmd += ["-c:a", "libopus", "-b:a", bitrate, "-f", "ogg", "pipe:1"]
    encoded = subprocess.run(cmd, input=pcm, stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=True).stdout
    return decode_to_float32(encoded, MAX_SECONDS)


def extract() -> None:
    ffmpeg = shutil.which("ffmpeg")
    rows = [r for r in load_rows(MANIFEST) if r["split"] in ("train", "test")]
    cached: dict[str, np.ndarray] = {}
    if AUG_FEATURES.exists():
        with np.load(AUG_FEATURES) as data:
            cached = {key: data[key] for key in data.files}
    todo = [r for r in rows if r["sample_id"] not in cached]
    print(f"{len(rows)} clips, {len(todo)} to augment and embed", flush=True)
    encoder = WavLMEncoder()
    started = time.perf_counter()
    for number, row in enumerate(todo, start=1):
        clean = decode_to_float32((MANIFEST.parent / row["path"]).read_bytes(), MAX_SECONDS)
        noisy = augment(clean, f"{row['split']}:{row['sample_id']}", ffmpeg)
        cached[row["sample_id"]] = window_features(encoder, noisy).astype(np.float32)
        if number % 100 == 0 or number == len(todo):
            print(f"  {number}/{len(todo)}  {(time.perf_counter() - started) / number:.2f} s/clip", flush=True)
            np.savez(AUG_FEATURES, **cached)


def score(head_path: Path, x: np.ndarray) -> list[float]:
    detector = TeamVoiceDetector(head_path, encoder=object())
    return [round(detector.probability(f), 4) for f in x]


def summary(rows, y, scores, threshold) -> dict:
    predicted = ["synthetic" if s >= threshold else "real" for s in scores]
    return {"metrics_at_frozen_threshold": rounded(binary_metrics(labels(y), predicted)),
            "eer": round(discrete_eer(labels(y), scores)["discrete_eer"], 4),
            **breakdown(rows, scores, threshold)}


def train() -> None:
    rows = load_rows(MANIFEST)
    with np.load(FEATURES) as data:
        clean = {key: data[key] for key in data.files}
    with np.load(AUG_FEATURES) as data:
        noisy = {key: data[key] for key in data.files}
    split = {name: [r for r in rows if r["split"] == name] for name in ("train", "dev", "test")}
    x_train, y_train = to_arrays(split["train"], clean)
    x_train_aug, _ = to_arrays(split["train"], noisy)
    x_train, y_train = np.concatenate([x_train, x_train_aug]), np.concatenate([y_train, y_train])
    x_dev, y_dev = to_arrays(split["dev"], clean)

    search = []
    for layer in range(x_train.shape[1]):
        for c in C_GRID:
            scaler, model = fit(x_train[:, layer], y_train, c)
            eer = discrete_eer(labels(y_dev), model.predict_proba(scaler.transform(x_dev[:, layer]))[:, 1].tolist())
            search.append({"layer": layer, "C": c, "dev_eer": eer["discrete_eer"], "threshold": eer["eer_threshold"]})
    best = min(search, key=lambda s: (s["dev_eer"], s["C"]))
    layer, c, threshold = best["layer"], best["C"], float(best["threshold"])
    scaler, model = fit(x_train[:, layer], y_train, c)
    AUG_HEAD.write_text(json.dumps({
        "encoder": ENCODER_NAME, "encoder_revision": ENCODER_REVISION, "layer": layer, "C": c, "threshold": threshold,
        "scaler_mean": scaler.mean_.tolist(), "scaler_scale": scaler.scale_.tolist(),
        "coef": model.coef_[0].tolist(), "intercept": float(model.intercept_[0]),
        "trained_on": "train split + one noise/phone/Opus-augmented copy of each train clip (scripts/augment_voice_model.py)",
    }) + "\n", encoding="utf-8")

    x_test, y_test = to_arrays(split["test"], clean)
    x_test_noisy, _ = to_arrays(split["test"], noisy)
    report = {"augmented_head": {"layer": layer, "C": c, "threshold": round(threshold, 6), "dev_eer": round(best["dev_eer"], 4)}, "results": {}}
    for name, head in (("current_head", DEFAULT_HEAD), ("augmented_head", AUG_HEAD)):
        head_threshold = json.loads(Path(head).read_text(encoding="utf-8"))["threshold"]
        x_dev_scores = score(head, x_dev)
        report["results"][name] = {
            "dev_eer": round(discrete_eer(labels(y_dev), x_dev_scores)["discrete_eer"], 4),
            "test_clean": summary(split["test"], y_test, score(head, x_test), head_threshold),
            "test_noisy": summary(split["test"], y_test, score(head, x_test_noisy), head_threshold),
        }
    REPORT.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    for name, result in report["results"].items():
        for test in ("test_clean", "test_noisy"):
            r = result[test]
            ru = r["by_source_or_generator"].get("FLEURS ru_ru test", {})
            print(f"{name:15s} {test:10s} acc {r['metrics_at_frozen_threshold']['accuracy']:.3f}  EER {r['eer']:.3f}  ru real flagged {ru.get('false_alarm_rate')}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=("extract", "train"))
    args = parser.parse_args()
    extract() if args.command == "extract" else train()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
