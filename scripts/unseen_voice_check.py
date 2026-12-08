"""Score synthetic English voices the voice model never saw, through the bot's own audio path.

  python scripts/unseen_voice_check.py --output evaluation/audio/unseen-voices-report.json

Generators (neither appears in any split of evaluation/audio/DATASET.md):
  sapi-en-zira     Windows SAPI "Microsoft Zira Desktop", rendered locally
  piper-en-ljspeech  Piper en_US-ljspeech-high (LJ Speech dataset, public domain), downloaded once
Texts are the 60 English messages of the synthetic test set (no personal data). Each clip is encoded
like a Telegram voice note (Opus 24 kbps) and scored with TeamVoiceDetector.analyze_telegram_audio,
exactly as the bot does. Only aggregate numbers are written. There is no matching real-speech set
here: false alarms on real English speech are in team-model-report.json (ASVspoof bona fide).
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import statistics
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]

import numpy as np  # noqa: E402
import soundfile as sf  # noqa: E402

from build_voice_dataset import encode_opus  # noqa: E402
from voiceshield.voice_model import TeamVoiceDetector  # noqa: E402

PIPER_DIR = ROOT / "models/piper"
LJSPEECH = "en/en_US/ljspeech/high/en_US-ljspeech-high"


def texts() -> list[str]:
    rows = [json.loads(line) for line in (ROOT / "data/messages_test.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    return [r["text"] for r in rows if r["language"] == "en"]


def render_sapi(items: list[str], voice: str, work: Path) -> list[tuple[np.ndarray, int]]:
    jobs = work / "jobs.json"
    jobs.write_text(json.dumps([{"id": str(i), "text": t} for i, t in enumerate(items)], ensure_ascii=False), encoding="utf-8")
    script = (
        "Add-Type -AssemblyName System.Speech;"
        f"$s = New-Object System.Speech.Synthesis.SpeechSynthesizer; $s.SelectVoice('{voice}');"
        f"$jobs = Get-Content -Raw -Encoding UTF8 '{jobs}' | ConvertFrom-Json;"
        f"foreach ($j in $jobs) {{ $s.SetOutputToWaveFile('{work}\\' + $j.id + '.wav'); $s.Speak($j.text) }};"
        "$s.Dispose()"
    )
    subprocess.run(["powershell", "-NoProfile", "-Command", script], check=True)
    return [sf.read(work / f"{i}.wav", dtype="float32") for i in range(len(items))]


def render_piper(items: list[str]) -> list[tuple[np.ndarray, int]]:
    from huggingface_hub import hf_hub_download
    from piper import PiperVoice

    model = PIPER_DIR / "en_US-ljspeech-high.onnx"
    if not model.exists():
        for suffix in (".onnx", ".onnx.json"):
            shutil.copy(hf_hub_download("rhasspy/piper-voices", LJSPEECH + suffix), PIPER_DIR / ("en_US-ljspeech-high" + suffix))
    espeak = Path(os.environ.get("ESPEAK_DATA", "D:/voiceshield-cache/espeak-ng-data"))
    voice = PiperVoice.load(model, espeak_data_dir=espeak)
    out = []
    for text in items:
        chunks = list(voice.synthesize(text))
        out.append((np.concatenate([c.audio_float_array for c in chunks]), chunks[0].sample_rate))
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    ffmpeg = shutil.which("ffmpeg")
    detector = TeamVoiceDetector()
    items = texts()
    report: dict[str, object] = {"threshold": detector.head["threshold"], "clips_per_generator": len(items), "generators": {}}
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        for name, render in (("sapi-en-zira", lambda: render_sapi(items, "Microsoft Zira Desktop", work)), ("piper-en-ljspeech", lambda: render_piper(items))):
            scores, labels = [], []
            for audio, rate in render():
                encode_opus(audio, rate, work / "clip.ogg", ffmpeg)
                result = detector.analyze_telegram_audio((work / "clip.ogg").read_bytes())
                labels.append(result["label"])
                if result["score"] is not None:
                    scores.append(result["score"])
            report["generators"][name] = {
                "detection_rate": round(labels.count("possible_synthetic") / len(labels), 3),
                "uncertain": labels.count("uncertain"),
                "median_score": round(statistics.median(scores), 3) if scores else None,
            }
            print(name, report["generators"][name], flush=True)
    text = json.dumps(report, indent=2)
    if args.output:
        args.output.write_text(text + "\n", encoding="utf-8")
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
