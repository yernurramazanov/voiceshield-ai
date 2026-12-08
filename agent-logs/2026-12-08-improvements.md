# 2026-12-08 — Improvement pass: Kazakh speech, video sound, voice false alarms, rules

Agent: Claude Code (Claude Opus 5.5); Gemini (via agy) wrote the 150-message dev set from `LABELING.md`. Yernur chose the four improvement areas and asked mid-session why the bot checked scams but not whether the voice was synthetic.

- Voice check: it had been off by default since the LCNN era; turned on by default, with a test that `VOICE_DETECTOR_ENABLED=0` turns it off.
- Video: videos and round video notes now go through the voice path. A 60 s Telegram-style MP4 with its index at the end failed through the FFmpeg pipe ("partial file"); fixed with an in-memory PyAV fallback, tests added.
- Rules: tuned on the new dev set, tested once (v2, clean). A link-weight change made on dev contradicted `LABELING.md` and was reverted after the test run; v3 is reported as test-informed (see `evaluation/README.md`).
- Kazakh ASR: compared three Kazakh-tuned Whisper models; Jazira1992 (ONNX only) was swapped for BauyrjanQ; KRASR (licence) and a 1.6 GB model (speed) were skipped. akuzdeuov/whisper-base.kk was chosen (real-speech WER 0.77 → 0.11, 2.2 s per clip).
- Voice false alarms: trained a head on noise/phone/Opus-augmented copies (feature extraction ~75 min on CPU). It halved Russian false alarms (12.7% → 6.0%) but raised English/Kazakh real false alarms and false alarms on noisy audio, so by the rule fixed before the run the current head was kept. Recorded as a negative result in DECISIONS.md.
- Not done here: AI-mode run on the 300-message test set, human check of Kazakh labels and UI strings, token/key rotation.
