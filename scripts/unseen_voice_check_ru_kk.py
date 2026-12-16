"""Score Russian/Kazakh synthetic voices the voice model never trained on, through the bot's audio path.

  python scripts/unseen_voice_check_ru_kk.py --output evaluation/audio/unseen-voices-ru-kk-report.json

Generators (none is in the train split of evaluation/audio/DATASET.md):
  piper-ru-irina  Piper ru_RU-irina-medium, never used in any split (licence not stated, so it is
                  used here for a local measurement only and no audio is kept or shared)
  sapi-ru-irina   Windows SAPI "Microsoft Irina Desktop": in the dev split (threshold choice), not in train
Texts are the Russian messages of the synthetic test set (no personal data). Each clip is encoded like
a Telegram voice note (Opus 24 kbps) and scored with TeamVoiceDetector.analyze_telegram_audio, exactly
as the bot does. Only aggregate numbers are written. False alarms on real Russian and Kazakh speech
(FLEURS test) are in team-model-report.json.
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
from unseen_voice_check import render_sapi  # noqa: E402
from voiceshield.voice_model import TeamVoiceDetector  # noqa: E402

PIPER_DIR = ROOT / "models/piper"


def texts(language: str) -> list[str]:
    rows = [json.loads(line) for line in (ROOT / "data/messages_test.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    return [r["text"] for r in rows if r["language"] == language]


def render_piper(items: list[str], name: str) -> list[tuple[np.ndarray, int]]:
    from piper import PiperVoice

    espeak = Path(os.environ.get("ESPEAK_DATA", "D:/voiceshield-cache/espeak-ng-data"))
    voice = PiperVoice.load(PIPER_DIR / f"{name}.onnx", espeak_data_dir=espeak)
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
    ru = texts("ru")
    report: dict[str, object] = {"threshold": detector.head["threshold"], "generators": {}}
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        generators = (
            ("piper-ru-irina", "unseen", lambda: render_piper(ru, "ru_RU-irina-medium")),
            ("sapi-ru-irina", "dev split only", lambda: render_sapi(ru, "Microsoft Irina Desktop", work)),
        )
        for name, seen, render in generators:
            scores, labels = [], []
            for audio, rate in render():
                encode_opus(audio, rate, work / "clip.ogg", ffmpeg)
                result = detector.analyze_telegram_audio((work / "clip.ogg").read_bytes())
                labels.append(result["label"])
                if result["score"] is not None:
                    scores.append(result["score"])
            report["generators"][name] = {
                "in_training": False,
                "seen": seen,
                "clips": len(labels),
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
