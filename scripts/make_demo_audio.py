"""Render the demo voice notes (synthetic voices only) into demo/audio/ as Telegram-like .ogg files.

  python scripts/make_demo_audio.py

Texts come from demo/messages.json (taken from the synthetic test set; no personal data).
Voices are open Piper TTS voices (ru_RU-denis CC0, kk_KZ-issai CC BY 4.0, en_US-libritts_r CC BY 4.0);
no real person's voice is imitated. The audio is generated locally and is not committed.
"""

from __future__ import annotations

import json
import os
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]

import numpy as np  # noqa: E402

from build_voice_dataset import encode_opus  # noqa: E402

VOICES = {"ru": "ru_RU-denis-medium", "kk": "kk_KZ-issai-high", "en": "en_US-libritts_r-medium"}


def main() -> int:
    from piper import PiperVoice

    ffmpeg = shutil.which("ffmpeg")
    espeak = Path(os.environ.get("ESPEAK_DATA", "D:/voiceshield-cache/espeak-ng-data"))
    items = [m for m in json.loads((ROOT / "demo/messages.json").read_text(encoding="utf-8")) if m.get("voice")]
    out_dir = ROOT / "demo/audio"
    out_dir.mkdir(exist_ok=True)
    loaded = {}
    for item in items:
        name = VOICES[item["language"]]
        voice = loaded.setdefault(name, PiperVoice.load(ROOT / "models/piper" / f"{name}.onnx", espeak_data_dir=espeak))
        chunks = list(voice.synthesize(item["text"]))
        audio = np.concatenate([c.audio_float_array for c in chunks])
        target = out_dir / f"{item['id']}.ogg"
        encode_opus(audio, chunks[0].sample_rate, target, ffmpeg)
        print(target.relative_to(ROOT))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
