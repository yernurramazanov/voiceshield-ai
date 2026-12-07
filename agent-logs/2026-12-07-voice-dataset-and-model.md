# 2026-12-07 — Voice dataset and team model, part 1 (Yernur)

Tool: Claude Code (Opus 5.5). Work in progress on branch `feat/voice-dataset`; stopped mid-build to continue on another session.

## What was done

- Downloaded FLEURS ru_ru / kk_kz (train, dev, test; CC-BY 4.0) and ASVspoof 2019 LA train + eval.
- Wrote `scripts/build_voice_dataset.py`: real FLEURS speech, synthetic ru/kk speech from FLEURS sentences (Piper voices, Meta MMS-TTS, Windows SAPI), and ASVspoof real/spoof. Speakers, sentences and synthetic generators never cross train/dev/test, so the test split uses generators the model has never seen. Every clip gets the same processing (silence trim, RMS normalisation, 8 s cap, Opus 24 kbps like a Telegram voice note).
- Wrote `src/voiceshield/voice_model.py` (frozen WavLM Base Plus layer means + logistic-regression head; same code for training and the bot) and `scripts/train_voice_model.py` (dev-selected layer, C and threshold; one frozen test run).
- Added tests for the new code and for Arnur's `evaluate_audio.py` / `audit_audio_manifest.py`, which had none.

## Where the agent was wrong or had to change course

- **Slow official mirror.** The University of Edinburgh download of ASVspoof 2019 LA ran at ~100 KB/s (~19 h). Switched to the Hugging Face mirror `Bisher/ASVspoof_2019_LA`. Because a mirror is unofficial, the builder checks every eval row's speaker, label and attack ID against the official eval protocol and stops on any mismatch.
- **Piper crashed** with a path from the developers' build machine: espeak-ng cannot open data paths that contain Cyrillic (`D:\файнал ии`). Fix: copy `espeak-ng-data` to an ASCII path and pass `--espeak-data`.
- **Not enough FLEURS dev sentences.** The first build stopped: FLEURS dev has only ~150 distinct sentences per language, and the script needs separate sentences for real and synthetic clips. Reduced dev to 70 + 70 per language. The failure was first hidden because `| grep` swallowed the exit code; later runs use `set -o pipefail`.
- **Unknown licence.** The Piper `ru_RU-irina` voice has no stated licence, so it was dropped; the Russian dev generator is the local Windows SAPI voice instead.
- **A refactor duplicated half a file.** A scripted replacement anchored on the first `def transcribe` (in the `Protocol` class) instead of the method, duplicating code in `transcription.py`. Noticed from an unexpected line count, restored from Git and redone with an exact anchor; tests passed before and after.
- **Wrong test expectation (mine, not Arnur's code).** A new test expected EER 0.5 for a perfectly reversed ranking; the correct value is 1.0, which Arnur's `discrete_eer` already returned.
- **Encoder speed.** WavLM features took ~2.5 s per 8 s clip while the dataset build was running, i.e. ~2 h for 3,300 clips. To re-measure on an idle CPU before deciding whether to shorten the window to 4 s.

## State when stopped

- 1,320 of 2,080 FLEURS + synthetic ru/kk clips encoded into `evaluation/audio/samples/` (ignored by Git). The newest clips were checked with ffprobe after stopping. Re-running the builder skips existing clips.
- ASVspoof clips, manifest, audit, feature extraction and training not run yet. No accuracy is claimed.
