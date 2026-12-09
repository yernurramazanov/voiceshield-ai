"""Experiment: add English Piper voices to the voice model's training data.

  python scripts/english_tts_experiment.py --output evaluation/audio/english-tts-experiment.json

Why: unseen_voice_check.py found the Piper English voice en_US-ljspeech caught only 45% of the time;
the training set has no English VITS voice (English synthetic speech is only ASVspoof 2019).
Added to *train* only: Piper en_US-libritts_r (CC BY 4.0; 5 speakers) and en_US-kristin (public
domain) reading the 30 English dev-set messages, 180 clips. Dev and test are unchanged; layer, C and
threshold are still chosen on dev. Compared with the current head on the frozen test split and on
unseen English voices read from the 60 English test messages:
  sapi-en-zira, piper-en-ljspeech (where the gap was found, so test-informed)
  piper-en-cori (en_GB-cori-high, public domain; never used before this run: the clean check)
Adopt rule, fixed before the run: test EER and real-clip false alarms no worse, and cori detection
higher. The candidate head goes to data/features/voice_head_en.json. Aggregates only.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import statistics
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]

import numpy as np  # noqa: E402

from build_voice_dataset import encode_opus  # noqa: E402
from evaluate_audio import binary_metrics, discrete_eer  # noqa: E402
from train_voice_model import C_GRID, FEATURES, MANIFEST, breakdown, fit, labels, load_rows, rounded, to_arrays  # noqa: E402
from unseen_voice_check import render_sapi  # noqa: E402
from voiceshield.audio import MAX_SECONDS, decode_to_float32  # noqa: E402
from voiceshield.voice_model import DEFAULT_HEAD, ENCODER_NAME, ENCODER_REVISION, TeamVoiceDetector, WavLMEncoder, window_features  # noqa: E402

PIPER_DIR = ROOT / "models/piper"
VOICES = {  # local file stem -> piper-voices path
    "en_US-libritts_r-medium": "en/en_US/libritts_r/medium/en_US-libritts_r-medium",
    "en_US-kristin-medium": "en/en_US/kristin/medium/en_US-kristin-medium",
    "en_US-ljspeech-high": "en/en_US/ljspeech/high/en_US-ljspeech-high",
    "en_GB-cori-high": "en/en_GB/cori/high/en_GB-cori-high",
}
LIBRITTS_SPEAKERS = (0, 100, 200, 300, 400)
EXTRA_FEATURES = ROOT / "data/features/english-tts-train.npz"
CANDIDATE = ROOT / "data/features/voice_head_en.json"  # variant B writes voice_head_en_real.json


def voice(stem: str):
    from huggingface_hub import hf_hub_download
    from piper import PiperVoice

    model = PIPER_DIR / f"{stem}.onnx"
    if not model.exists():
        for suffix in (".onnx", ".onnx.json"):
            shutil.copy(hf_hub_download("rhasspy/piper-voices", VOICES[stem] + suffix), PIPER_DIR / f"{stem}{suffix}")
    return PiperVoice.load(model, espeak_data_dir=Path(os.environ.get("ESPEAK_DATA", "D:/voiceshield-cache/espeak-ng-data")))


def synth(v, text: str, speaker: int | None = None):
    from piper import SynthesisConfig

    chunks = list(v.synthesize(text, syn_config=SynthesisConfig(speaker_id=speaker)))
    return np.concatenate([c.audio_float_array for c in chunks]), chunks[0].sample_rate


def as_voice_note(audio, rate, work: Path, ffmpeg: str) -> bytes:
    encode_opus(audio, rate, work / "clip.ogg", ffmpeg)
    return (work / "clip.ogg").read_bytes()


def librispeech(folder: Path, work: Path, ffmpeg: str):
    """Real English (CC BY 4.0): 9 clips from each of 20 speakers for training, 6 clips from each of
    the other 20 speakers as an unseen real-speech check. Speakers sorted by id, split alternately."""
    from voiceshield.audio import SAMPLE_RATE

    speakers = sorted(p for p in folder.iterdir() if p.is_dir())
    encoder = WavLMEncoder()
    train, check = [], []
    for number, speaker in enumerate(speakers):
        files = sorted(speaker.rglob("*.flac"))
        take = files[:: max(1, len(files) // 9)][:9] if number % 2 == 0 else files[1:: max(1, len(files) // 6)][:6]
        for path in take:
            samples = decode_to_float32(path.read_bytes(), 8.0)
            note = as_voice_note(samples, SAMPLE_RATE, work, ffmpeg)
            if number % 2 == 0:
                train.append(window_features(encoder, decode_to_float32(note, MAX_SECONDS)).astype(np.float32))
            else:
                check.append(note)
    print(f"  LibriSpeech: {len(train)} train clips, {len(check)} check clips", flush=True)
    return np.stack(train), check


def messages(name: str) -> list[str]:
    rows = [json.loads(line) for line in (ROOT / "data" / name).read_text(encoding="utf-8").splitlines() if line.strip()]
    return [r["text"] for r in rows if r["language"] == "en"]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--librispeech", type=Path, help="LibriSpeech dev-clean folder: variant B also adds real English speech")
    args = parser.parse_args()
    ffmpeg = shutil.which("ffmpeg")
    work = Path(tempfile.mkdtemp())

    # 1. extra synthetic training clips -> WavLM layer means (cached)
    if EXTRA_FEATURES.exists():
        with np.load(EXTRA_FEATURES) as data:
            extra = data["x"]
    else:
        encoder = WavLMEncoder()
        feats = []
        libritts, kristin = voice("en_US-libritts_r-medium"), voice("en_US-kristin-medium")
        jobs = [(libritts, s) for s in LIBRITTS_SPEAKERS] + [(kristin, None)]
        for v, speaker in jobs:
            for text in messages("messages_dev.jsonl"):
                note = as_voice_note(*synth(v, text, speaker), work, ffmpeg)
                feats.append(window_features(encoder, decode_to_float32(note, MAX_SECONDS)).astype(np.float32))
            print(f"  voice done ({len(feats)} clips)", flush=True)
        extra = np.stack(feats)
        np.savez(EXTRA_FEATURES, x=extra)

    real_train, real_check_notes = np.zeros((0,) + extra.shape[1:], dtype=np.float32), []
    if args.librispeech:
        real_train, real_check_notes = librispeech(args.librispeech, work, ffmpeg)

    # 2. retrain exactly like train_voice_model.py, with the extra clips in train
    rows = load_rows(MANIFEST)
    with np.load(FEATURES) as data:
        cached = {key: data[key] for key in data.files}
    split = {name: [r for r in rows if r["split"] == name] for name in ("train", "dev", "test")}
    x_train, y_train = to_arrays(split["train"], cached)
    x_train = np.concatenate([x_train, extra, real_train])
    y_train = np.concatenate([y_train, np.ones(len(extra), dtype=int), np.zeros(len(real_train), dtype=int)])
    x_dev, y_dev = to_arrays(split["dev"], cached)
    search = []
    for layer in range(x_train.shape[1]):
        for c in C_GRID:
            scaler, model = fit(x_train[:, layer], y_train, c)
            eer = discrete_eer(labels(y_dev), model.predict_proba(scaler.transform(x_dev[:, layer]))[:, 1].tolist())
            search.append({"layer": layer, "C": c, "dev_eer": eer["discrete_eer"], "threshold": eer["eer_threshold"]})
    best = min(search, key=lambda s: (s["dev_eer"], s["C"]))
    scaler, model = fit(x_train[:, best["layer"]], y_train, best["C"])
    candidate = CANDIDATE.with_name("voice_head_en_real.json") if len(real_train) else CANDIDATE
    candidate.write_text(json.dumps({
        "encoder": ENCODER_NAME, "encoder_revision": ENCODER_REVISION, "layer": best["layer"], "C": best["C"], "threshold": float(best["threshold"]),
        "scaler_mean": scaler.mean_.tolist(), "scaler_scale": scaler.scale_.tolist(),
        "coef": model.coef_[0].tolist(), "intercept": float(model.intercept_[0]),
        "trained_on": "train split + 180 Piper English clips (libritts_r x5 speakers, kristin)" + (f" + {len(real_train)} real LibriSpeech dev-clean clips" if len(real_train) else "") + " (scripts/english_tts_experiment.py)",
    }) + "\n", encoding="utf-8")

    # 3. compare both heads: frozen test split, then unseen English voices through the bot's audio path
    x_test, y_test = to_arrays(split["test"], cached)
    test_texts = messages("messages_test.jsonl")
    unseen = {"sapi-en-zira": render_sapi(test_texts, "Microsoft Zira Desktop", work)}
    for name, stem in (("piper-en-ljspeech", "en_US-ljspeech-high"), ("piper-en-cori", "en_GB-cori-high")):
        v = voice(stem)
        unseen[name] = [synth(v, t) for t in test_texts]
    notes = {name: [as_voice_note(a, r, work, ffmpeg) for a, r in clips] for name, clips in unseen.items()}
    if real_check_notes:
        notes["real-librispeech-unseen-speakers"] = real_check_notes  # real speech: the rate here is a false-alarm rate

    report: dict[str, object] = {"candidate": {k: best[k] for k in ("layer", "C", "dev_eer")}, "extra_train_clips": len(extra), "extra_real_train_clips": len(real_train), "heads": {}}
    for name, head in (("current_head", DEFAULT_HEAD), ("english_tts_head" if not len(real_train) else "english_tts_plus_real_head", candidate)):
        threshold = json.loads(Path(head).read_text(encoding="utf-8"))["threshold"]
        scorer = TeamVoiceDetector(head, encoder=object())
        scores = [round(scorer.probability(f), 4) for f in x_test]
        predicted = ["synthetic" if s >= threshold else "real" for s in scores]
        result = {"test": {"metrics_at_frozen_threshold": rounded(binary_metrics(labels(y_test), predicted)),
                           "eer": round(discrete_eer(labels(y_test), scores)["discrete_eer"], 4), **breakdown(split["test"], scores, threshold)},
                  "unseen_english_voices": {}}
        detector = TeamVoiceDetector(head)
        for voice_name, clip_notes in notes.items():
            out = [detector.analyze_telegram_audio(n) for n in clip_notes]
            result["unseen_english_voices"][voice_name] = {
                "detection_rate": round(sum(o["label"] == "possible_synthetic" for o in out) / len(out), 3),
                "median_score": round(statistics.median(o["score"] for o in out if o["score"] is not None), 3)}
        report["heads"][name] = result
        m = result["test"]["metrics_at_frozen_threshold"]
        print(name, "test acc", m["accuracy"], "EER", result["test"]["eer"], "real recall", m["real_recall"], result["unseen_english_voices"], flush=True)
    shutil.rmtree(work, ignore_errors=True)
    text = json.dumps(report, ensure_ascii=False, indent=2)
    if args.output:
        args.output.write_text(text + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
