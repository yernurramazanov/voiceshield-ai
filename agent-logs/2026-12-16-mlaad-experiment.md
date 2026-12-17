# 2026-12-16 — MLAAD modern-TTS experiment

Agent: Claude (Claude Code desktop), working for Yernur. The user approved the experiment in chat, accepted the MLAAD terms and logged in to Hugging Face themself; the token never passed through chat.

## What was done

- Wrote `scripts/mlaad_experiment.py`: lists the MLAAD ru/kk folders, downloads 40 clips per system to `D:\voiceshield-cache\mlaad`, splits systems by family into train / held out, retrains the WavLM + logistic-regression head with the train clips added, and compares both heads on our test split, the held-out systems and the rugpt.io clip from the user's manual test.
- The first run was paused at the user's request after 567 clips were cached and restarted later; the restart reused the cache.
- Result: held-out detection 31% → 99%, but test EER and real-speech false alarms got worse, so the rule fixed before the run says not to adopt. Documented in DECISIONS.md, README and `evaluation/audio/DATASET.md`.

## Problems

- None blocking. The candidate head stays local; the bot's `DEFAULT_HEAD` is unchanged.
