# 2026-12-09 (night) — Latency, speech-to-verdict, unseen English voices

Agent: Claude Code (Claude Opus 5.5), running unattended overnight at Yernur's request ("plan something for the night, 5-6 hours"). Nothing was merged.

- Latency re-measured with the Kazakh model: median 8.2 s, all 30 clips within 15 s.
- `asr_verdict_check.py` gained the bot's own pipeline: Kazakh verdict agreement 85% (was 55% with `small`).
- New `unseen_voice_check.py`: Zira 100%, Piper ljspeech ~46% caught, a gap not visible in the main test split.
- `english_tts_experiment.py`, two variants, adopt rule written into the script before running: (A) Piper English voices in train; (B) plus LibriSpeech real English. Both made test EER worse (0.047 → 0.062); A raised real-English false alarms, B made ljspeech detection worse. Neither adopted; recorded in DECISIONS.md.
- Voices fine-tuned on a named reader (alba, hfc_female, jenny_dioco, amy) were skipped.
- AI test run: batch 2 was scheduled for 05:07 local time, after the free quota reset.
