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

## Continued 2026-12-07/08 — training and evaluation

- **4-second windows.** On an idle CPU WavLM still took ~2.75 s per 8 s clip. Switched training and serving to the same 4-second windows (up to 5 per clip, duration-weighted mean): ~1.5 s per window. Training uses each clip's first window; the bot averages windows.
- **Extraction was interrupted twice** (once by the agent being stopped, once by the laptop going idle overnight). The feature cache is saved every 100 clips, so each restart resumed rather than starting over. For the overnight run the user left the laptop on and the session kept it from idle-sleeping.
- **Training** (`scripts/train_voice_model.py train`): layer 5, C = 0.001, threshold 0.4497, all chosen on dev by lowest EER. Dev EER 0.046. Test was scored once: accuracy 0.958, EER 0.047; real clips flagged 4.7%, synthetic caught 96.2%.
- **Comparison with the borrowed LCNN on the same test split:** accuracy 0.810, EER 0.158; it flags 34.9% of real clips at its default threshold.
- **Checks for "too good to be true".** Per-language test EER was ~0 for Kazakh and 0.10 for Russian. To see how much is a dataset shortcut, the agent trained a probe on 8 simple signal statistics (silence share, energy spread, spectral centroid, zero-crossing rate, duration) with no WavLM (`scripts/shortcut_probe.py`): test EER 0.20 overall, 0.067 Russian, 0.153 Kazakh, 0.353 English. So real-vs-TTS recording differences explain part of the ru/kk separation; the WavLM model is clearly better than the probe, but its ru/kk numbers likely overstate performance on real Telegram audio. This is reported in README and DECISIONS rather than hidden.
- **Agent slip:** the first probe run crashed because the agent called `condition_audio` without its sample-rate argument; fixed and rerun.
- **Gitignore:** the generic `models/` rule also hid `src/voiceshield/models/voice_head.json` (50 KB of weights, no data); added an exception so the bot's head is committed.
