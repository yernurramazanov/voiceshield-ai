# 2026-12-08 — Latency measurement and transcription quality

Agent: Claude Code (Opus). Run overnight while the user was away; the user had asked for an unattended multi-hour plan. Nothing was merged.

1. Wrote `scripts/measure_latency.py` (times the voice model, local transcription and the text verdict on test clips, models preloaded). First run: median 16.8 s, 30% within 15 s; transcription 14.5 s median, one 89 s outlier.
2. Profiled three Whisper set-ups on the same 30 clips: `small` as before (max 99 s), `small` without temperature fallback (max 30 s), `base` (median 4.5 s). Language detection alone took ~6 s with `small` and ~2 s with `base`.
3. Speed alone was not enough to choose `base`, so the agent built a quality check (`scripts/asr_verdict_check.py`): 40 held-out text test messages synthesized with Piper, Opus-encoded, transcribed, then checked whether the rules verdict on the transcript matches the verdict on the original. `small` 90% / 70% (ru / kk), `base` 80% / 60%, `base` detection + `small` decoding same as `small` at ~10 s. Median word error rate for Kazakh was ~93% even with `small`.
4. Chose `base` detection + `small` decoding with no temperature fallback; re-measured: median 11.2 s, p95 18.3 s, 90% within 15 s. Updated tests (fake Whisper now records decoding options; new test for a separate language detector). 51 tests pass.

Limitations: TTS speech is cleaner than real voice notes; LLM call time and Telegram transfer are not included in the latency figures; one laptop CPU.
