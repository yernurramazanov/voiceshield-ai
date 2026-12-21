# Decisions

## 2026-12-07 — Bootstrap from an empty public repository

- The local folder and the public GitHub repository were empty. The shell could not resolve GitHub, and `.git/config` was not writable, so this work starts as a local scaffold without a remote or commits.
- Chose a standard-library Python implementation to keep clean-machine setup small and offline baseline behavior testable.
- Added a multilingual, explainable rules baseline and an optional LLM second opinion. This provides a real model-based content analysis path plus a measurable non-model baseline; it does not pretend rules alone satisfy the substantive-AI requirement.
- Chose an OpenAI-compatible API surface so the team can configure a provider without hard-coding or committing a key. External model calls need a team's key and must be measured with the configured model.
- Telegram voice messages are transcribed transiently and never written to disk by this app. A cloud provider still receives the media for transcription when that feature is used.
- Deferred the proposed voice-clone detector because the repository contained no model, approved dataset, or evaluation protocol. The assignment prohibits deepfakes of real people; the proposal's “own cloned samples” must be clarified and must not be recreated from identifiable real voices.
- The current pilot set is synthetic and much smaller than the proposal's ~300-message target. No performance claim is made until the set is expanded, reviewed, and evaluated.
- The first baseline run exposed weak recall for the Suspicious class (9%); cue coverage was expanded. The refreshed development-pilot run scored accuracy 0.667 and macro F1 0.684. Since the rules were adjusted while reviewing the pilot, these figures are development diagnostics, not held-out performance.
- The proposal's 15-second response goal has not been measured. The MVP makes sequential API calls for voice transcription and text analysis, so latency depends on Telegram and the selected providers; measure it before claiming the target.
- Added `--mode compare` to the evaluation runner so the AI and baseline are scored on identical examples and macro-metric deltas are printed together. Running it requires the team's configured API and may incur provider charges.
- This session is documented as a summary, not a verbatim agent transcript. Future team members should add genuine exports/notes for their own sessions.

## 2026-12-07 — Proposal review and evaluation harness check

- Read the submitted one-page proposal. The main scope gap is the voice-authenticity classifier: current voice support only transcribes Telegram audio and analyzes the transcript for scam content. Do not describe transcription as deepfake detection.
- Kept Google Safe Browsing and automatic family-group checking as stretch goals; neither is needed to close the current MVP gap.
- Added an integration-style unit test for `scripts/evaluate.py --mode compare`: it checks both systems run against each input example and verifies the reported accuracy delta. The first test draft assumed batch ordering; the script actually calls baseline then AI per example, so the fixture order was corrected after the failing test exposed it.
- Integrated the compact LCNN/ONNX detector as an opt-in research prototype, not the team's model. Its model card says research-only, its training data is ASVspoof 2019 LA, and newer generators/noise/phone audio can lower accuracy. Weights are fetched from a pinned revision and SHA-256 checked, kept out of Git, and run locally in memory. No audio benchmark was available, so no authenticity metric is claimed.
- The official ASVspoof 2021 deepfake evaluation set is 34.5 GB, so downloading the entire set is not an appropriate default for this student MVP. Prefer a documented, reproducible subset and a separate split if the team proceeds.
- No provider credential, real Telegram token, labeled 300-message corpus, audio dataset, or student reflection was available in this session. Those items remain genuinely pending; no score or personal contribution is fabricated.

## 2026-12-07 — Free API setup

- Switched `.env.example` to OpenRouter's OpenAI-compatible endpoint with the `openrouter/free` router so students can start without purchasing model credits. An account API key is still required and must be created/stored by the team, never committed.
- The router can choose different free models across requests. Added the actual served model ID to `Analysis` and the evaluation report so results show which model(s) produced them. These routed results are an initial smoke/evaluation run, not perfectly controlled model research.
- The documented free-variant cap is currently 50 requests/day. A full 42-item comparison fits one run under that cap; run the two-item smoke check first only if the team accepts that it also consumes request quota.
- OpenRouter free transcription availability is not assumed. Voice transcription stays optional and needs its own compatible free service/model or a local transcription implementation.
- Ran one full 42-example compare on 2026-12-07. The LLM+rules hybrid scored accuracy 0.857 / macro F1 0.853; baseline scored 0.667 / 0.684. Eight distinct free model IDs served the run. This is a useful pilot signal, not a fixed-model benchmark or held-out result; the JSON summary and limits are in `evaluation/openrouter-free-2026-12-07.json`.

## 2026-12-07 — Experimental voice-signal integration

- Added an opt-in local LCNN audio signal for Telegram voice, using FFmpeg pipes so submitted audio is not written to disk. The detector is disabled by default and transcription/content analysis still runs if the optional model cannot load.
- Added in-memory PCM parsing, 3-second windows, capped 60-second analysis, a pinned model revision/checksum, optional dependencies, privacy-oriented ignore rules, and tests for the adapter and Telegram response.
- Ran the suite: 22 tests passed. Tests use a fake ONNX session; they do not prove the third-party model's accuracy or a real Telegram/audio end-to-end result.
- The pretrained model is research-only and is not a team-trained model. It is a prototype until the students obtain permitted data, train/fine-tune a model, and report held-out metrics or obtain an instructor-approved scope change.

## 2026-12-07 — Local audio evaluation harness

- Added `scripts/evaluate_audio.py` and `evaluation/audio/README.md` to resume the pending voice evaluation work. The harness requires a local JSONL manifest and an explicit split (defaults to `test`); it reports aggregate binary metrics, a discrete finite-sample EER, model revision/checksum, and per-clip inference time.
- Audio files, manifest contents, paths, and sample identifiers are not included in the report or committed by this change. Only locally approved audio is accepted; the evaluator caps encoded files at 20 MB.
- No audio dataset was present or obtained in this session. No detector accuracy claim is made; the next blocker is a licensed/consented, frozen, speaker/source-separated dataset and team review of the split and labels.
- The public repository was cloned to the current workspace because the original local project folder from the shared chat was not present here. After the user authorized publication, the changes were pushed on `codex/audio-evaluation-harness` and opened as draft PR #1; `main` was not changed.

## 2026-12-07 — Audio manifest audit and dataset selection

- Added a path-free manifest audit that checks labels, split names, required provenance fields, file availability/size, and whether declared speaker/source/generator groups cross splits. The audit cannot prove that the metadata is truthful; the team still needs to review source licensing, labels, and split construction.
- Identified the official ASVspoof 2021 DF evaluation data as a candidate. Its maintainers publish it under ODC-By, but its four archives total 34.5 GB. The data was not downloaded. The team must check source/speaker overlap with the LCNN's ASVspoof 2019 training data before treating a score as independent evidence.
- Added no audio files, private sample manifest, keys, or generated voices. No audio evaluation was run.

## 2026-12-07 — Local voice transcription (Yernur)

- The free OpenRouter route has no transcription model, so Telegram voice messages failed with the default `.env.example`. Added `src/voiceshield/transcription.py`: Whisper via faster-whisper on CPU (int8) is now the default backend; the OpenAI-compatible API stays available with `TRANSCRIPTION_BACKEND=api`. Audio no longer has to leave the machine for transcription.
- Agent mistake caught by a real run: the first version decoded audio with `faster_whisper.decode_audio`, and unit tests with a fake model passed, but a real OGG clip failed with `TypeError` because faster-whisper 1.2.1 passes `metadata_errors` to PyAV 19, which removed it. Switched decoding to FFmpeg pipes (16 kHz mono float32), the same approach the voice detector already uses, instead of pinning an old PyAV.
- Whisper often mislabels Kazakh as a related language, so language detection is restricted to ru/kk/en by taking the highest-probability supported language.
- Measured on two synthetic Windows-TTS clips (~9 s, RU and EN), 8-thread laptop CPU: `small` = 6.4 s language detection + 7.7 s decoding (beam 1) / 9.1 s (beam 5); `base` = 2.4 s + 3.3 s. Both sizes produced identical, correct transcripts. Chose `small` with greedy decoding as the default for Kazakh quality; latency against the 15-second target is still to be measured end to end with the LLM call.
- Cross-agent review: Antigravity CLI (Gemini, read-only) reviewed the change. Accepted findings: language fallback never returned None because Whisper reports every language (our fake model hid it), FFmpeg protocol whitelist for untrusted input, absolute FFmpeg path, invalid `WHISPER_BEAM_SIZE`, releasing voice bytes earlier. Rejected or deferred findings and reasons are in `agent-logs/2026-12-07-local-transcription-and-gemini-review.md`.
- Found while testing with real audio: the LCNN detector from the previous session always failed on real clips because FFmpeg's piped WAV header reports 2^31-1 frames; its unit tests used hand-made WAV bytes, so they passed. Fixed by counting frames actually read and capping at 60 s instead of rejecting longer clips. On two synthetic Windows-TTS clips it now scores 0.92/0.95 synthetic; this is a smoke test, not an evaluation.

## 2026-12-07 — Held-out text test set and rule revision (Yernur)

- The 42-message pilot is too small and was used for rule tuning, so it cannot show real performance. Added a 300-message held-out test set (`data/messages_test.jsonl`; ru 120, kk 120, en 60; Scam/Suspicious/Safe 40/25/35%) and a labeling guide (`evaluation/LABELING.md`).
- To keep the test set independent of the rules, it was written by a different agent (Gemini via Antigravity CLI) that was told to read only the labeling guide, not `src/`, `tests/` or the pilot. It was committed before the first evaluation on it, and no rule was changed after seeing its results. Its labels come from the same LLM and were only spot-checked; a human check (especially Kazakh) is still open.
- Rules were revised on the pilot only: a request for a code/password/PIN is now Scam on its own (weight 5); remote-access/app-install requests are a separate, heavier cue; added callback requests, lost/broken-phone stories and missing ru/kk/en phrasings. The pilot now scores 1.0, which reflects tuning, not quality.
- Held-out rules baseline: accuracy 0.647, macro F1 0.622, false-alarm rate 2.9%, scam warning rate 80.8% (exact Scam recall 0.392). The main failure is calling scams Suspicious, and 19% of scams get no warning. The baseline is kept as an explainable fallback and as the comparison point for the AI mode, whose 300-message run is still pending (it exceeds the free quota).
- `scripts/evaluate.py` now reports false-alarm rate, scam warning rate, exact Scam recall, per-language metrics and per-message latency.

## 2026-12-08 — Team voice model trained and evaluated (Yernur)

- The voice check now defaults to the team's own model: frozen WavLM Base Plus (`microsoft/wavlm-base-plus`, pinned revision) layer-mean features with a logistic-regression head trained on our dataset (`evaluation/audio/DATASET.md`). This replaces the borrowed LCNN as default and satisfies the proposal's "own model" requirement; the LCNN stays available as `VOICE_DETECTOR=lcnn` for comparison.
- Layer 5, C = 0.001 and the threshold were chosen on dev; test (900 clips, unseen speakers/sentences/generators) was scored once: accuracy 0.958, EER 0.047, versus LCNN 0.810 / 0.158 on the same clips.
- Known weaknesses kept visible: 12.7% of real Russian clips are flagged; a no-WavLM probe on simple signal statistics already reaches EER 0.067 on Russian and 0.20 overall, so part of the ru/kk result is a recording-chain shortcut. No modern commercial voice clones were tested. The score is a warning signal that can only raise the text verdict.
- Clips are scored in 4-second windows (up to 5) to keep CPU latency down; training and serving share the same decode and conditioning code.

## 2026-12-08 — Latency and transcription quality (Yernur)

- Measured end-to-end local latency for a voice message (`scripts/measure_latency.py`; 30 test clips of 8 s; models preloaded; rules verdict; no Telegram transfer or LLM call). With Whisper `small` for both detection and decoding: median 16.8 s, only 30% within the 15 s target, and one clip took 91 s because of Whisper's temperature-fallback retries.
- Changes: language detection now uses Whisper `base` (`WHISPER_DETECT_MODEL_SIZE`), decoding stays on `small`; temperature fallback and conditioning on previous text are off. Result on the same clips: median 11.2 s, p95 18.3 s, 90% within 15 s.
- Rejected: `base` for decoding too (4.5 s, but it changed the scam verdict more often: 80% / 60% agreement for ru / kk vs 90% / 70% with `small`).
- Found a major limit: on TTS-read test messages Whisper `small` has ~93% word error rate for Kazakh (31% for Russian). Kazakh voice content checks are unreliable; this is reported in README and is the main follow-up (a Kazakh-tuned ASR model).

## 2026-12-08 — Bot language and unsure-AI false alarms (Yernur)

- Found in the first live Telegram demo: replies mixed English frame text with Russian model reasons, and "see you tomorrow at 6 at the cafe" was called Suspicious (the rules said Safe; a free model said Suspicious at 25% confidence).
- The reply frame (verdict, headings, voice notes, footer) now follows the message language (ru/kk/en, same detector as the rules); `/start`, errors and unsupported-message replies follow the sender's Telegram interface language, defaulting to Russian. The language code is read per message and not stored.
- AI merge rule: an AI "Suspicious" below 0.5 confidence on a message the rules call Safe is reported as Safe. Confident AI warnings and AI "Scam" still raise the verdict; rule warnings still cannot be lowered by the AI. The prompt no longer suggests Suspicious when evidence is missing and asks for reasons in the message's language.
- Trade-off: an unsure model can no longer flag a scam the rules miss. This rule was made before the 300-message AI run, so that run measures it (false-alarm rate vs scam warning rate).
- Videos and round video notes are now checked through their sound track, like voice messages (voice model + transcript). Telegram MP4s often keep their index at the end, which an FFmpeg pipe cannot seek to, so when the pipe fails the audio is decoded in memory with PyAV (already installed with faster-whisper), MP4 demuxer only. Still no temporary files. Faces/video deepfakes are not analysed.
- The voice authenticity check is now on by default (`VOICE_DETECTOR_ENABLED` defaults to on; `0` turns it off). It had been off since the borrowed LCNN was the only, experimental detector, so the live demo checked voice content but not whether the voice was synthetic.

## 2026-12-08 — Rules revised on a separate dev set (Yernur)

- Added `data/messages_dev.jsonl` (150 messages, Gemini from `LABELING.md` only, committed before use) so the rules can be tuned without touching the test set.
- New general cues: card number shared for a transfer; card-data requests (CVV, expiry, card PIN, banking password); fees to receive a payout; "can't talk / don't call"; unsolicited job/loan/cash-on-delivery offers; writing from another or temporary number; a push to open a link.
- Test, clean run (v2): exact Scam recall 0.392 → 0.617, scam warning rate 0.808 → 0.900, false alarms unchanged at 2.9%, accuracy 0.677.
- After that run we saw that weakening a bare link (a dev-driven change) contradicted `LABELING.md` and hid 23 link-only Suspicious test messages; it was restored to the guide's rule. v3: accuracy 0.760, scam warning rate 0.950, exact Scam recall 0.667, false alarms 6.7%. v3 is reported as test-informed, not as a clean held-out score.

## 2026-12-08 — Kazakh speech model (Yernur)

- Compared three Kazakh-tuned Whisper models with our multilingual `small` (`scripts/compare_kazakh_asr.py`, `evaluation/kazakh-asr-comparison.json`): 40 real Kazakh FLEURS test recordings plus 20 TTS-read Kazakh test messages, language forced to Kazakh, int8 CPU.
- Median word error rate on real speech: `small` 0.77, akuzdeuov/whisper-base.kk 0.11 (2.2 s per clip), BauyrjanQ/whisper-small-kk 0.53, a Kazakh large-v3-turbo CT2 0.07 but 26 s per clip (too slow for the 15 s target).
- Chosen: akuzdeuov/whisper-base.kk (Apache-2.0) for speech detected as Kazakh; Russian/English stay on `small`. Not compared: Jazira1992 model (ONNX only), KRASR models (licence "other"), a 1.6 GB CT2 model (too slow).
- Limits: the `base` detector picks Kazakh for 78% of real Kazakh clips, the rest still use `small`; the model may have seen FLEURS in training (card lists KSC2 only), so the FLEURS score may be optimistic. The TTS set (verdict agreement 0.8 vs 0.5) is the more independent check.

## 2026-12-08 — Noise-augmented voice model tried, not adopted (Yernur)

- Goal: cut the 12.7% false alarms on real Russian clips, which may come from a recording-chain shortcut (real clips are noisy, TTS is clean). `scripts/augment_voice_model.py` added one noisy copy of every train clip, real and synthetic alike: coloured noise or mains hum at 5–25 dB SNR, telephone band-pass on half, Opus 12–24 kbps. Layer, C and threshold were still chosen on the clean dev split.
- Rule set before the run: adopt only if it is better without losing detection. Test results (`evaluation/audio/augmentation-report.json`), current → augmented:
  - clean test: accuracy 0.958 → 0.936; real Russian flagged 12.7% → 6.0%, but all real clips flagged 4.7% → 6.7% (English ASVspoof real 0.7% → 10.7%, Kazakh 0.7% → 3.3%); Piper `ruslan` caught 89% → 71%.
  - noisy copy of test: accuracy 0.889 → 0.908; synthetic caught 83% → 95%, but real clips flagged 5.3% → 13.8%.
- Decision: keep the current head. The augmentation moved false alarms between languages instead of removing them, and it raises false alarms on noisy real calls, the case users will send. The script and report stay in the repository as a documented negative result.

## 2026-12-09 — Review pass: Kazakh routing, dev labels, batched AI run (Yernur)

- Kazakh speech routing: Whisper `base` often names a related Turkic language (or even Lithuanian) for Kazakh speech. When the top guess is not ru/kk/en, the Turkic probabilities now count toward Kazakh and the best supported language is always used. Chosen on FLEURS dev (Kazakh reaching the Kazakh model 82% → 90%), confirmed on FLEURS test (86.7% → 92.7%); no Russian clip moved to Kazakh on either split. Speech in another language is now decoded as ru/kk/en instead of letting Whisper choose; the rules only read those three languages anyway.
- Dev labels: 7 link-only Safe messages relabeled Suspicious to match `LABELING.md`. Test labels unchanged after an agent review of the 120 Kazakh messages (not a substitute for the human check).
- AI evaluation: `evaluate.py --predictions ... --batch N` caches each AI verdict so the 300-message run can span several days of free quota. It stops on the first provider error instead of mixing in rules fallbacks.
- README and `/start` text brought up to date (video and video notes, voice check on by default, team model instead of LCNN).

## 2026-12-09 — Night checks: latency, speech-to-verdict, unseen English voices (Yernur)

- Latency re-measured with the Kazakh model (same 30 clips): median 8.2 s, p95 10.8 s, all within 15 s (was 11.2 s / 18.3 s / 90%).
- Speech-to-verdict on 40 TTS-read test messages through the bot's own pipeline: Kazakh verdict agreement 85% (Whisper `small` alone 55%), Russian 80%.
- Unseen English voices (`scripts/unseen_voice_check.py`): Windows Zira 100% caught, Piper ljspeech ~46%. Training has no English VITS voice.
- Experiment (`scripts/english_tts_experiment.py`): 180 Piper English clips (libritts_r ×5 speakers, CC BY 4.0; kristin, public domain) added to train only; dev/test unchanged. Rule fixed before the run: test EER and real false alarms no worse, and the never-used Piper `cori` voice caught more often. Result: cori 80% → 97%, ljspeech 47% → 93%, but test EER 0.047 → 0.062 and real English (ASVspoof bona fide) false alarms 0.7% → 7.3%. Not adopted.
- Variant B adds 180 real English clips (LibriSpeech dev-clean, CC BY 4.0, 20 speakers) as well; 120 clips from the other 20 speakers form a real-speech check. Result: test EER 0.062 again, cori 93%, ljspeech down to 28% (LJ Speech and LibriSpeech are both audiobooks, so the model can learn "audiobook sound = real"), real LibriSpeech false alarms 3.3% → 0.8%. Not adopted. The English VITS gap stays documented in README; a fix needs real English speech from varied recording chains, not one more corpus.
- Voices not used: Piper `alba`, `hfc_female`, `jenny_dioco`, `amy` are fine-tuned on a named reader's voice or have unclear licences.

## 2026-12-15 — Bot reliability, unseen Russian voices, demo kit (Yernur)

- The bot showed nothing for 10–20 s on voice and answered "could not analyze" whenever the free AI quota ran out or a free model returned non-JSON (this happened during the AI test run). Now: a "⏳ checking" note that is edited into the verdict; a rules fallback with a visible "AI unavailable, rules only" line; polling backoff 3–60 s. The evaluation script still stops on AI errors, so AI metrics never mix in rules verdicts.
- Unseen Russian voices (`scripts/unseen_voice_check_ru_kk.py`): Piper `ru_RU-irina` 95.8% caught, SAPI Irina 100%. A manual rugpt.io clip was rated human-like (26% synthetic). Silero TTS (ru, Kazakh) was planned as a further unseen generator but its model package runs bundled code on load, and the agent's safety check blocked that, so it was not used.
- No retraining: the measured unseen ru voices are already caught, and no modern commercial ru/kk TTS data was available offline. The remaining gap is documented, not hidden.
- Demo kit (`demo/`): 11 synthetic test-set messages, a script for a 2.5-minute video, and `scripts/make_demo_audio.py` for Piper voice notes (audio not committed). The dry run shows the voice model missing the English Piper voice, as expected from the unseen-voice checks.

## 2026-12-16 — MLAAD modern-TTS retraining experiment (Yernur)

- Trigger: in a manual test the bot rated a rugpt.io voice as human-like (26% synthetic). No modern ru/kk TTS data was available offline, so the team used MLAAD (`mueller91/MLAAD`, CC BY-NC 4.0, gated with automatic approval; the user accepted the terms and logged in to Hugging Face). Experiment-only: MLAAD audio is cached outside the repository and is not part of the dataset manifest.
- Setup (`scripts/mlaad_experiment.py`): 40 clips per system, each turned into an 8 s Opus voice note like the bot receives. Systems were grouped into families (XTTS, Qwen3-TTS, MOSS, Audio8, dots.tts) and every third family plus Kazakh drama-3 was held out: 9 systems held out, 17 (680 clips) added to train. Layer, C and threshold chosen on dev EER as before; dev/test unchanged.
- Rule fixed before the run: adopt only if test EER is no worse, real-speech false alarms on test are no worse, and held-out MLAAD detection is higher.
- Result, current → MLAAD head: held-out MLAAD caught 31.4% → 98.6%; rugpt.io clip 0.27 → 0.99. But test EER 0.047 → 0.064, accuracy 0.958 → 0.936, real clips flagged 4.7% → 6.4% (English 0.7% → 7.3%, Kazakh 0.7% → 6.0%, Russian 12.7% → 6.0%), Piper `ruslan` caught 89% → 68%.
- Decision: keep the current head (fails two of three conditions). The candidate head stays local (`data/features/voice_head_mlaad.json`, ignored by Git); script and report are committed as a documented result. The modern-TTS gap is now measured, not one anecdote: 31% detection on held-out modern ru/kk systems.

## 2026-12-19 — "Not sure" voice answers and automatic tests (Yernur)

- Problem: every score below the threshold was shown as "more human-like", which is false reassurance when modern TTS is mostly missed (31% caught on held-out MLAAD systems).
- Change: scores in [0.29, 0.4497) get a "not sure, check the person another way" answer; the human-like answer now says modern AI voices are often missed. The start of the band is stored in the head file as `not_sure_from`; a retrained head has none until `scripts/voice_uncertain_band.py` is run for it.
- Rule fixed before looking at scores: smallest bound (step 0.01) with at most 10% of real dev clips in the band. Test and MLAAD clips were only reported. Weights and threshold are unchanged, so earlier detection and false-alarm figures still hold.
- Effect, share falling in the band: real test clips 6.9% (Russian 12.0%), synthetic test clips 3.6%, 680 modern MLAAD clips (systems from the train side of the 2026-12-16 experiment, unseen by the bot's model) 22.9%; 30.6% of those MLAAD clips still look human-like. The rugpt.io clip (0.27) stays just below the band; the bound was not moved to fit one clip.
- "Not sure" does not change the scam verdict; only "synthetic" raises it, as before.
- GitHub Actions runs the unit tests on Python 3.11 and 3.12 for every pull request and push to `main`. It uses no secrets and downloads no models.
- The new Kazakh sentences were written by the coding agent and need a native-speaker check.

## 2026-12-20 — Varied real speech: two retraining rounds, not adopted (Yernur)

- Question: do the bot's voice model figures hold on recordings people really send? Both designs and adoption rules were committed before their results (`46b4f23`, `9a2854e`). Data sources and licences: `evaluation/audio/DATASET.md`.
- **Finding: the current head is unreliable on everyday recordings.** `fresh` group (533 real, 668 synthetic): EER 0.520 (chance level), 41.5% of real clips flagged, 31.9% of synthetic caught. Real clips flagged by source: podcast 95% (only 20 clips), Golos far-field 88%, Kazakh conversation 56%, Common Voice en 26%, ru 20%, LibriSpeech 5%. The test EER of 0.047 describes clean read speech, not field use.

| Head | fresh EER / real flagged / caught | confirm EER / real flagged / caught | old test EER / real flagged / caught |
|---|---|---|---|
| Current (bot) | 0.520 / 41.5% / 31.9% | 0.425 / 30.0% / 42.6% | 0.047 / 4.7% / 96.2% |
| Round 1: varied speech + modern TTS in train | 0.051 / 7.5% / 96.0% | not scored | 0.104 / 2.4% / 80.9% |
| Round 2: also more Piper voices, mean + std pooling | 0.057 / 6.2% / 94.6% | 0.040 / 4.0% / 96.9% | 0.124 / 6.7% / 79.8% |

- Round 1 failed one condition (old-test EER no worse). Round 2 relaxed that to "at most 0.01 worse", before its run, and still failed it, and also failed "old-test real false alarms no worse". Both miss Piper `ruslan` (89% → 19% and 27%) and ASVspoof A18 (90% → 53% and 33%); round 2 flags 16.7% of real ASVspoof clips.
- Decision: the rule is applied as written, so the bot's head is unchanged and there is no third round on these groups. Candidate heads stay local (`data/features/`, ignored by Git).
- Limits: `confirm` uses other files of corpora that are also in training (Common Voice, Golos, KSC2), so its 4% is optimistic for new recording types. Golos and KSC2 speakers are unlabelled, so speaker overlap is possible. Far-field and podcast were never trained on. Per-system rates rest on 7–40 clips.
- Open for the team: the choice is between a head that is good on clean read speech and older TTS (current) and one that is better on everyday recordings and modern TTS (round 2). Choosing round 2 would be a product decision that overrides the rule and must be recorded as such.
- Bot change: the "synthetic" answer now says the model often mistakes noisy or distant real speech for synthesis (ru/kk/en). Scores, threshold and verdict rules are unchanged, so a false "synthetic" still raises a harmless message to Suspicious. The Kazakh sentence was written by the coding agent and needs a native-speaker check.
- Added when this entry was merged with `main`: the bot's default is now the open model tropa-voice-mini (see the entry "An open model becomes the default AI-voice detector"). The findings above describe the team head, which stays available with `VOICE_DETECTOR=team`. The caveat about noisy recordings is shown for that head only.

## 2026-12-20 — Captions, hidden links and recordings without words

- The bot now checks captions of photos, files and videos, and the addresses behind text links. Scam messages are often a picture with a caption, or a "click here" whose address is not visible in the text.
- A video's caption and speech are judged as one message. If the recording cannot be downloaded or transcribed, the caption is still checked.
- A caption verdict says that the picture or file itself was not analyzed, so Safe is not read as covering the image. Reading text inside images stays out of scope.
- If no words are recognized and there is no caption, the bot gives the voice score and states that there is no verdict. A synthetic score alone does not raise a verdict here, because the voice model is unreliable on noisy recordings.
- Any ordinary link hidden behind text now makes a message Suspicious, as `LABELING.md` already says for visible links. This will also flag harmless forwarded posts with links.
- Privacy is unchanged: captions and links are processed like text, sent only to the configured AI provider, and neither stored nor logged.

## 2026-12-20 — An open model becomes the default AI-voice detector

- Trigger: in a live test by the user the bot called an AI-generated clip more likely human. The user asked for an open model to be added instead of waiting for another team head.
- Compared as released, without training: the team head, NII `wav2vec-small-anti-deepfake` (CC BY-NC-SA 4.0) and `tropa-voice-mini` (Apache-2.0). Thresholds come from real dev clips only. The adoption rule was written before the candidates were scored; it is in `scripts/compare_open_voice_models.py`.

| Model | Test EER | Real clips flagged | Synthetic clips caught |
|---|---|---|---|
| Team head | 0.354 | 47.9% | 72.8% |
| NII wav2vec-small | 0.108 | 10.8% | 88.8% |
| tropa-voice-mini | 0.019 | 2.4% | 98.4% |

- Both candidates passed the rule; tropa-voice-mini has the lower dev EER (0.035 against 0.055) and was adopted. `VOICE_DETECTOR=team` and `lcnn` remain.
- **The default detector is now a third-party model. It must not be presented as trained by the team.** The team's own contribution in this part is the WavLM head, its data set and the evaluation.
- Costs: a 1.3 GB download, about 5 s instead of 1 s per 8 s clip. Audio still stays on the machine.
- Safety of the file: only safetensors weights and a JSON config are downloaded, from a pinned revision; the weights must match a pinned SHA-256. No code from the model's repository is run. Our network gives the published scores within 0.01 on 10 PyAra clips.
- Limits: undisclosed training data, so overlap with the test clips cannot be excluded; about 40 clips per source; one older Kazakh TTS system; no real phone calls. The team head's older test set was not scored with the new model.
- The new Kazakh sentence in the reply was written by the coding agent and needs a native-speaker check.

## 2026-12-20 — The AI setting stays, with its false alarms documented

- The AI + rules mode flags 22.9% of the Safe test messages. A comparison with named models and a stricter prompt was started on dev messages, with its adoption rule committed first.
- Round 1 was stopped after 17 messages: the AI alone called 2 of 4 Suspicious messages Safe, the current setting none. Round 2 was stopped after 3 messages and has no result.
- Reason for stopping: about 430 more requests were needed and the free quota is 50 a day. The user decided to finish without it.
- The bot therefore keeps the free router and its prompt. The script and the saved answers are in the closed pull request 28 (branch `feat/fewer-ai-false-alarms`).

## 2026-12-20 — Claude for the text check: supported, not switched on by the rule

- The client can call Claude through Anthropic's Messages API (`AI_BASE_URL=https://api.anthropic.com/v1`), still with the standard library only. It refuses to send a key to an address of another provider.
- On the test set Claude Haiku 5.5 with the stricter prompt beat the free router (accuracy 0.917 against 0.830, 17 against 24 of 105 Safe messages flagged, no scam missed by either). Details: `evaluation/README.md`.
- It failed one condition of the rule fixed in advance: Russian false alarms rose from 5 to 7 of 42. So the bot's setting is unchanged by the rule. Using Claude anyway is a product decision for the team.
- Privacy: with Claude, message texts and transcripts go to Anthropic instead of OpenRouter. Cost: about $0.0002 per message.

## 2026-12-20 — The team's bot uses Claude Haiku 5.5, against the rule

- The user decided to switch the bot to Claude Haiku 5.5 after seeing the result above. **This overrides the adoption rule**, which did not allow Russian false alarms to rise (5 to 7 of 42).
- Reasons: 7 fewer false alarms in total, 9 fewer in Kazakh, no scam missed, 4 fewer Suspicious messages called Safe, a median answer in 2 s instead of 11 s, and no limit of 50 requests a day.
- With a Claude address the client uses the stricter prompt that was measured. Other providers keep the earlier prompt, and `.env.example` keeps the free router, so the project still runs without paying.

## 2026-12-20 — Claude is told which language to answer in

- With the measured prompt Claude explained 13 of 60 Russian and Kazakh dev messages in English, and many Kazakh ones in Russian. The client now names the language it recognized in the message.
- Checked again on the dev and test messages: the count found no explanation in another language (it can miss some, see the next entry) and the verdicts are no worse overall (test: 13 of 105 Safe messages flagged, 17 before; 8 of 75 Suspicious ones called Safe, 7 before). See `evaluation/README.md`.
- When a recording cannot be transcribed, the bot's window now says why (no words, or a fault), never what was in it.

## 2026-12-20 — Human check of Kazakh labels: the labels stay

- Arnur labeled 40 Kazakh test messages. Arnur agreed with the labels on whether to warn in 33 of 37 decided cases, but on the exact label in only 21 of 40, mostly because of calling Scam messages Suspicious. Details: `evaluation/README.md`.
- The frozen labels are unchanged. A second Kazakh-speaking labeler is needed before any of them is.
- The Kazakh phrases of the bot still need careful proofreading.
- Correction: the earlier statement that every Claude explanation is in the message's language was too strong. A Russian explanation of a Kazakh message was seen once; a stricter recount of 60 answers found none.

## 2026-12-20 — Release v1.0 and the demo video

- The demo is attached to the `v1.0` release and is not stored in Git, to keep the repository small. It shows a face, voices and a first name; the user confirmed that everyone in it agreed to publication. This is material made for the demo, not a message sent to the bot by someone else; the bot still stores nothing.
- The false alarm in the video was kept and labeled. The rules were not changed for it: they are measured on the frozen test set, and one message is not a reason to tune them.

## 2026-12-20 — Coding agents used, and the switch from Codex to Claude Code

- Recorded late; the course asks for tool switches to be written here. Who did what comes from `agent-logs/` and `REFLECTION.md`, the reason from Yernur (21 December).
- Codex was used for Aibyn's and Arnur's work of 2026-12-07: the first documentation, the first version of the bot with its tests, the free AI route, the first voice detector and the audio evaluation scripts.
- Yernur did not switch: the work from Yernur's account used Claude Code from the start (2026-12-07, local voice transcription). The proposal names Claude Code as the main agent.
- **Aibyn and Arnur moved from Codex to Claude Code because Codex refused some work on this project.** As Yernur describes it, Codex suspected them of being scammers and asked them to prove who they are. The exact message was not saved. It resembles OpenAI's cyber safety checks, which can limit an account until the user verifies their identity ([Trusted Access for Cyber](https://openai.com/index/trusted-access-for-cyber/), [Codex documentation](https://developers.openai.com/codex/concepts/cyber-safety)); that this was the cause is our guess. The project itself warns people about scams.
- Gemini, through the Antigravity CLI, reviewed the transcription and voice-model code and wrote the 300 test and 150 development messages (7–8 December). It did not write the program code.
- This changed only who writes the code, not what the bot does. Claude Haiku 5.5 inside the bot is a separate decision (see "The team's bot uses Claude Haiku 5.5, against the rule").

## 2026-12-20 — The team's model returns as a second opinion (replaced on 21 December by the vote below)

- Why: the proposal promises a voice check by our own model, but after the switch to tropa-voice-mini our model no longer ran in the bot. Yernur decided to show it as well.
- **tropa-voice-mini still decides.** The team model's answer is an extra line and never changes the verdict. When one model says synthetic and the other human-like, the bot says that they disagree and advises calling back.
- Head: the round-2 candidate of `scripts/varied_speech_round2.py`. **Its adoption rule rejected it as the main model** (old-test EER 0.124 against 0.047, 80% of synthetic clips caught against 96%), and that result stands. It is used here in a weaker role because the current team head flags 30-48% of everyday real recordings, which would make a second opinion useless. No new training was done.
- "Not sure" range: 0.25 to 0.4864, chosen on real clips of dev and dev2 with the rule of `scripts/voice_uncertain_band.py` (`evaluation/audio/vote-band.json`). On the confirm group, real clips: 4.0% synthetic-like, 9.8% not sure; synthetic clips: 96.9% synthetic-like, 3.1% not sure, none human-like.
- Checked through the bot's own code on 46 confirm clips: features match training, 40 real clips gave no "synthetic-like", 6 synthetic ones were all caught. Cost: about 2-3 s per 8 s clip on an i5-8265U, so a voice reply may exceed the 15 s target on this laptop; the total time with both models was not measured.
- **Both models on the same clips (21 December): the team model does not suffice alone.** `scripts/compare_team_and_open.py`; the rule was committed before any result: in each of three groups the team model may be at most 2 points worse. It failed in two.

| Group (real / synthetic clips) | Real flagged: team / open | Synthetic caught: team / open |
|---|---|---|
| Familiar corpora, modern TTS (43 / 34) | 4 / 0 | 34 / 32 |
| Unfamiliar recordings, modern TTS (8 / 39) | 0 / 0 | 38 / 37 |
| Old test set, older TTS (31 / 33) | 2 / 0 | 23 / 32 |
| All (82 / 106) | 6 / 0 | 95 / 101 |

- Of 10 synthetic clips the team model missed or was unsure about on the old test, 6 are the Piper `ruslan` voice. It called none of the 106 synthetic clips human; the open model called 3 human. The two contradicted each other on 6 of 82 real and 3 of 106 synthetic clips.
- The planned sample was 952 clips. It was cut to 200 for lack of time, before any result was seen; the order was random, and 12 clips were too quiet or short. With so few clips, differences of one to three clips mean nothing, and there are only 8 unfamiliar real clips.
- Speed on an i5-8265U, 8 s clip: team 2.3 s, open 9.6 s (4 clips each). With transcription, a voice reply with both models is likely to take longer than 15 s on this laptop.
- Training data include MLAAD (CC BY-NC 4.0), so this head is for non-commercial use.
- The code that loads this kind of head is Aibyn's, from the closed pull request 26. The new Kazakh phrases need a native-speaker check.

## 2026-12-21 — The two voice models vote, the team's model has 51%

- Yernur decided that the team's model should be the main one and that both should vote 51/49, with the surer model winning. The "second opinion that never changes the verdict" was not released.
- Formula (`src/voiceshield/voice_vote.py`): each score is put on a common scale (0.25 = start of the model's "not sure" range, 0.5 = its threshold); the result is 0.51 x team + 0.49 x open, read on the same scale. A model far from 0.5 pulls the result its way; equally sure and opposite answers are decided by the team model. If one model fails, the other answers alone.
- The formula and a condition were committed (`1a69fe6`) before the vote was computed on the clips; their scores for each single model were already known. Condition: no more real clips flagged and no fewer synthetic ones caught than the team model alone. It was met.

| All 188 clips | Real flagged / not sure (of 82) | Synthetic caught / not sure / called human (of 106) |
|---|---|---|
| Vote 51/49 | 0 / 10 | 104 / 2 / 0 |
| Vote, open model on one window (shipped) | 0 / 10 | 103 / 3 / 0 |
| Team model alone | 6 / 9 | 95 / 11 / 0 |
| Open model alone | 0 / 7 | 101 / 2 / 3 |

- **What this does not show.** The vote and the open model differ by three synthetic clips, which can be chance. With nearly equal weights, 51/49 and 50/50 would differ only when the two are almost equally sure of opposite answers; "main" is mostly a matter of presentation and ties. Modern synthetic clips all come from MLAAD, which is also in the team model's training data (other systems).
- The result can raise the verdict, as a single model's did before.
- Cost before speedups: 19-24 s for an 8 s clip on an i5-8265U, before the LLM call. **Speedups (same day): about 12-13 s.**
  - The voice check runs in parallel with transcription.
  - Our encoder keeps only the 3 WavLM layers the head reads; scores are identical (checked on 3 clips).
  - The open model scores only the middle 6 s. Condition committed before scoring (`2ae0876`): the vote may flag at most one more real clip and catch at most one fewer synthetic clip. Result on the 188 clips: real flagged 0 (same), synthetic caught 103 instead of 104. Met. Alone, the one-window open model caught 98 instead of 101.
  - Tried and dropped: int8 quantization of the open model and 8 threads (under 10% faster). `VOICE_DETECTOR=open` or `team` uses one model.
- The new Kazakh phrases need a native-speaker check. The demo video of `v1.0` shows the earlier reply.

## 2026-12-21 — Night checks: the vote on new sources, the full comparison, reply time

- **The vote on Aibyn's set** (`scripts/vote_on_open_voice_set.py`, rule in its docstring, committed in `2d5c4a1` before any score). Everyday recordings and TTS systems that the retrained team head never saw (RuASD, YouTube, commercial TTS, Golos far-field, KSC2 conversation). Scored as shipped: team head, open model on one 6 s window, 51/49 vote. 1019 clips scored, 33 too quiet or short.

| Test split (167 real / 367 synthetic) | Real flagged | Synthetic caught | Synthetic called human |
|---|---|---|---|
| Vote 51/49 (shipped) | 4 | 359 | 5 |
| Open model alone | 3 | 360 | 3 |
| Team model alone | 17 | 340 | 12 |

  - Condition (vote within 2 points of the open model on both): **met**. But on this set the vote is not better than the open model alone, as it looked on the 188 clips; it is one clip worse on each side. The team model alone flags 10% of real clips (10 of 40 YouTube clips) and misses ElevenLabs voices more often.
  - Dev split (147 / 338): vote 1 real flagged and 335 caught; open 2 and 318; team 16 and 322. The open model's threshold was chosen on this split, so it is shown, not used for the decision.
- **The full comparison, 952 clips planned** (`scripts/compare_team_and_open.py`, same rules as before; 902 scored by both, 50 too quiet or short). Open model on full windows:

| All clips (390 real / 512 synthetic) | Real flagged | Synthetic caught / not sure / called human |
|---|---|---|
| Vote 51/49 | 2 | 498 / 14 / 0 |
| Vote, open model on one window (shipped) | 2 | 495 / 17 / 0 |
| Team model alone | 24 | 467 / 37 / 8 |
| Open model alone | 1 | 481 / 21 / 10 |

  - The vote condition (no worse than the team model alone): **met**. The team model alone: **fails** the 2-point rule in all three groups, as on 188 clips.
  - **The one-window condition fails on this sample.** It allowed at most one fewer synthetic clip caught; the shipped vote catches 495 instead of 498 (0.6 points), with the same real clips flagged. The rule was written for 188 clips; it is reported as it stands, and the bot is not changed by this check. The team decides whether the 6-7 s saved is worth it.
- **Reply time, whole voice message** (bot code, the transcript sent to the LLM; 6 clips of 8-9 s, i5-8265U): the local `.env` uses the free OpenRouter route, not Claude, and no Claude key is on this machine, so the time with Claude was not measured. With the free route: 36 s for the first clip (loading), then 15, 78, 19, 33, 18 s. The free route's waiting time dominates; the part before the LLM stays at about 12-13 s.

## 2026-12-21 — The one-window open model stays

- The team (Yernur) decided to keep the open model on the middle 6 s, although its condition failed on 902 clips: 495 instead of 498 synthetic clips caught (0.6 points), the same 2 of 390 real clips flagged, and the 3 missed clips answered "not sure", not "human".
- Why: it saves 6-7 s per voice message and keeps the reply near the 15 s target; the loss is under one point. The failed condition stays recorded as failed; the rule is not rewritten.
- **Reply time with Claude, measured after Yernur switched the local `.env` to Claude Haiku 5.5** (bot code, 5 clips of 8-9 s after one warm-up, i5-8265U): 13.7, 16.9, 13.0, 16.9, 14.1 s, median 14.1 s; within the 15 s target for most clips. The first message after start took 71 s (models load).
