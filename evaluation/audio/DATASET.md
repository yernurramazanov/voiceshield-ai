# Voice authenticity dataset (local, not committed)

Built by `scripts/build_voice_dataset.py` (seed 2026). Audio and the manifest stay on the team's machine (`evaluation/audio/samples/`, `evaluation/audio/manifest.jsonl`, both ignored by Git); only aggregate reports are committed. `dataset-summary.json` lists the exact counts produced by the last build.

## Sources

| Source | Used for | Licence |
| --- | --- | --- |
| [FLEURS](https://huggingface.co/datasets/google/fleurs) `ru_ru`, `kk_kz` | real read speech, Russian and Kazakh | CC-BY 4.0 |
| [ASVspoof 2019 LA](https://www.asvspoof.org/index2019.html) via HF mirror `Bisher/ASVspoof_2019_LA` | real and spoofed English speech (TTS and voice conversion, attacks A01–A18) | ODC-By |
| [Piper](https://github.com/OHF-Voice/piper1-gpl) voices `ru_RU-denis`, `ru_RU-dmitri` | synthetic Russian | CC0 |
| Piper voice `ru_RU-ruslan` | synthetic Russian | CC-BY-NC-SA 4.0 |
| Piper voices `kk_KZ-issai` (6 speakers), `kk_KZ-iseke`, `kk_KZ-raya` (IS2AI Kazakh TTS) | synthetic Kazakh | CC-BY 4.0 |
| Meta MMS-TTS `facebook/mms-tts-rus`, `facebook/mms-tts-kaz` | synthetic Russian / Kazakh | CC-BY-NC 4.0 |
| Windows SAPI voice "Microsoft Irina Desktop" | synthetic Russian, generated locally | Windows system voice |

Synthetic ru/kk clips read FLEURS sentences with off-the-shelf TTS voices. No real person's voice was cloned and no personal data is involved. The Piper `ru_RU-irina` voice was not used because its licence is not stated. Non-commercial licences (MMS, Ruslan) are acceptable for this course project; they would need replacing for any commercial use.

The HF mirror of ASVspoof is unofficial, so the builder compares every eval row (speaker, label, attack ID) with the official eval protocol (`ASVspoof2019.LA.cm.eval.trl.txt`) and stops on any mismatch. All 71,237 rows matched.

Experiment-only sources (2026-12-09; not in the manifest or the bot's model): Piper `en_US-libritts_r` (CC BY 4.0), `en_US-kristin`, `en_US-ljspeech`, `en_GB-cori` (public domain datasets), Windows SAPI "Microsoft Zira Desktop", and [LibriSpeech](https://www.openslr.org/12) dev-clean (CC BY 4.0, real English). See `scripts/unseen_voice_check.py` and `scripts/english_tts_experiment.py`.

Experiment-only source (2026-12-16; not in the manifest or the bot's model): [MLAAD](https://huggingface.co/datasets/mueller91/MLAAD) (CC BY-NC 4.0, gated, auto-approved), the 26 modern Russian and 2 Kazakh TTS systems, 40 clips each, cached outside the repository. MMS-TTS and Griffin-Lim folders were skipped (MMS is already in our test split). See `scripts/mlaad_experiment.py`.

Experiment-only sources (2026-12-20; not in the manifest or the bot's model, cached outside the repository, nothing redistributed). Licences are as shown on the dataset cards:

| Source | Use | Licence |
|---|---|---|
| Common Voice 17 ru/en (`fixie-ai/common_voice_17_0`) | real, crowd recordings | CC0 |
| Golos crowd and far-field (`bond005/sberdevices_golos_*`) | real, phone and far-field | "other" (Sber) |
| Russian LibriSpeech (`istupakov/russian_librispeech`) | real, audiobooks | CC BY 4.0 |
| `bond005/podlodka_speech` | real, podcast (20 clips) | no licence stated; check only, never trained on |
| KSC2 parts (`meetkai/kazakh-asr-eval`) | real Kazakh: read, broadcast, parliament, conversation | CC BY 4.0 / CC0 / MIT tags by part |
| LibriSpeech dev-clean | real, audiobooks; English TTS texts | CC BY 4.0 |
| MLAAD ru/kk/en | modern TTS | CC BY-NC 4.0 |

Piper voices denis, dmitri, irina, issai, libritts_r and kristin were synthesized locally. See `scripts/varied_speech_experiment.py` and `scripts/varied_speech_round2.py`.

Evaluation-only sources (2026-12-20; not in the manifest, nothing trained on them, nothing redistributed), used by `scripts/compare_open_voice_models.py`: [RuASD](https://huggingface.co/datasets/lab260/RuASD) (CC BY-NC 4.0; 12 Russian TTS systems and OpenSTT), [garystafford/deepfake-audio-detection](https://huggingface.co/datasets/garystafford/deepfake-audio-detection) (CC BY 4.0; six commercial English TTS systems and YouTube speech), Common Voice 17 ru/en (CC0), Golos far-field ("other", Sber), KSC2 parts of `meetkai/kazakh-asr-eval` (CC BY 4.0 / CC0 / MIT by part), and Kazakh clips made locally with MMS-TTS (CC BY-NC 4.0).

## Splits

Speakers, source sentences/recordings and synthetic generators never cross splits (checked by `scripts/audit_audio_manifest.py`). The test split therefore measures detection of **voices and systems the model never saw in training**, with one caveat: Piper voices appear in every split, so the Piper (VITS) architecture is familiar even though the test voices (`ruslan`, `raya`) are not. MMS-TTS, Windows SAPI (dev) and ASVspoof A13–A18 are genuinely new systems; the report breaks results down per generator so the two cases can be told apart.

| Split | Real | Synthetic generators |
| --- | --- | --- |
| train | FLEURS ru/kk train (300 + 300); ASVspoof train bona fide (300) | Piper denis, dmitri (ru), issai (kk); ASVspoof A01–A06 |
| dev | FLEURS ru/kk dev (70 + 70); ASVspoof eval bona fide, speaker half A (100) | Windows SAPI Irina (ru), Piper iseke (kk); ASVspoof A07–A12 |
| test | FLEURS ru/kk test (150 + 150); ASVspoof eval bona fide, speaker half B (150) | Piper ruslan (ru), raya (kk), MMS-TTS rus/kaz; ASVspoof A13, A14, A15, A17, A18 |

Each split is balanced 50/50 real/synthetic. FLEURS does not publish speaker IDs, but its own train/dev/test splits are speaker-disjoint, so FLEURS splits map one-to-one onto ours. ASVspoof dev and train share attack systems, so our dev and test both come from the ASVspoof eval partition with disjoint speakers; A16 and A19 are excluded from test because they reuse the A04/A06 training algorithms. Real and synthetic clips within a split use different sentences.

## Processing

Every clip, real or synthetic, gets the same pipeline so that recording artefacts cannot give the label away: trim leading/trailing silence (−40 dB relative to the peak, 0.1 s padding), cap at 8 s, normalise to −23 dBFS RMS, then encode as mono 16 kHz Opus at 24 kbps, which is similar to a Telegram voice note. The bot applies the same trimming and normalisation (`voiceshield.audio.condition_audio`) before scoring.

## Known limitations

- Real Russian and Kazakh speech is read speech recorded for FLEURS, not spontaneous phone or Telegram calls.
- The synthetic speech comes from open TTS systems (VITS-based Piper and MMS, SAPI) and 2019-era ASVspoof attacks. Modern commercial voice-cloning services are likely harder to detect, and none were used.
- Possible shortcut: synthetic speech has digital silence in pauses, while real recordings carry background noise; trimming only removes silence at the edges. Per-generator results and a check for suspiciously perfect scores are used to watch for this.
- FLEURS real clips and synthetic clips come from different recording chains. Shared processing reduces this difference but cannot remove it, so part of what the model learns may be dataset-specific.
