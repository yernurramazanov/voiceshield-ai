"""Measure local voice-message latency against the 15-second target.

  python scripts/measure_latency.py --clips 30 --output evaluation/latency-report.json

Times the steps the bot runs for one voice message, with models already loaded:
team voice model, local Whisper transcription, and the text verdict (rules, or the
configured LLM with --ai). Telegram download/upload time is not included. Clips come
from the local audio manifest's test split; the report holds aggregate timings only.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import platform
import random
import statistics
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from voiceshield.ai import analyze  # noqa: E402
from voiceshield.audio import decode_to_float32  # noqa: E402
from voiceshield.config import load_local_env  # noqa: E402
from voiceshield.risk import combine_with_voice  # noqa: E402

TARGET_SECONDS = 15.0


def summary(values: list[float]) -> dict[str, float]:
    ordered = sorted(values)
    p95 = ordered[min(len(ordered) - 1, round(0.95 * (len(ordered) - 1)))]
    return {"median_s": round(statistics.median(ordered), 2), "p95_s": round(p95, 2), "max_s": round(ordered[-1], 2)}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--manifest", type=Path, default=ROOT / "evaluation/audio/manifest.jsonl")
    parser.add_argument("--clips", type=int, default=30)
    parser.add_argument("--ai", action="store_true", help="Use the configured LLM for the text verdict (one request per clip)")
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.ai:
        load_local_env(ROOT / ".env")

    rows = [json.loads(line) for line in args.manifest.read_text(encoding="utf-8").splitlines() if line.strip()]
    rows = [r for r in rows if r["split"] == "test"]
    random.Random(args.seed).shuffle(rows)
    rows = rows[: args.clips]

    from voiceshield.transcription import LocalWhisperTranscriber
    from voiceshield.voice_model import TeamVoiceDetector

    started = time.perf_counter()
    transcriber = LocalWhisperTranscriber()
    transcriber._load()
    detector = TeamVoiceDetector()
    detector.analyze_samples(decode_to_float32((args.manifest.parent / rows[0]["path"]).read_bytes(), 8.0))  # warm-up
    load_seconds = time.perf_counter() - started

    steps: dict[str, list[float]] = {"voice_model": [], "transcription": [], "text_verdict": [], "total": []}
    durations = []
    for number, row in enumerate(rows, start=1):
        audio = (args.manifest.parent / row["path"]).read_bytes()
        durations.append(len(decode_to_float32(audio, 300.0)) / 16_000)
        t0 = time.perf_counter()
        signal = detector.analyze_telegram_audio(audio)
        t1 = time.perf_counter()
        transcript = transcriber.transcribe(audio, "voice.ogg", "audio/ogg")
        t2 = time.perf_counter()
        combine_with_voice(analyze(transcript[:6000], use_ai=args.ai), signal, transcript)
        t3 = time.perf_counter()
        for name, value in (("voice_model", t1 - t0), ("transcription", t2 - t1), ("text_verdict", t3 - t2), ("total", t3 - t0)):
            steps[name].append(value)
        print(f"  {number}/{len(rows)}  total {t3 - t0:.1f} s", file=sys.stderr, flush=True)

    report = {
        "clips": len(rows),
        "clip_seconds": summary(durations),
        "text_verdict": "LLM" if args.ai else "rules baseline (no LLM call)",
        "model_load_and_warmup_s": round(load_seconds, 1),
        "per_message": {name: summary(values) for name, values in steps.items()},
        "within_15s_target": round(sum(v <= TARGET_SECONDS for v in steps["total"]) / len(rows), 3),
        "machine": {"cpu": platform.processor(), "system": platform.platform()},
        "not_included": ["Telegram file download and reply upload", "LLM call" if not args.ai else "none"],
    }
    text = json.dumps(report, ensure_ascii=False, indent=2)
    if args.output:
        args.output.write_text(text + "\n", encoding="utf-8")
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
