# VoiceShield AI — implementation plan

## Goal

Deliver a locally runnable, evaluated messenger-scam warning MVP. The product must analyze text and Telegram voice messages, explain its verdict, protect submitted media from local retention, and include a reproducible evaluation.

## Scope decisions

1. Build the text pipeline and a transparent baseline first.
2. Add an LLM second opinion behind an OpenAI-compatible API configuration; the API key is optional for baseline use and required for AI evaluation.
3. Add Telegram text/voice intake and transient transcription after the analysis core works.
4. Keep the voice-clone detector separate until the team selects a permitted model/dataset and documents how its labels were obtained. Do not clone an identifiable real person's voice.
5. Measure the baseline and model on the same held-out, synthetic multilingual pilot set; expand to at least the proposal's planned ~300 labeled messages before final claims.

## Proposal trace and current state (2026-12-08)

| Proposal item | Current state | Next evidence needed |
| --- | --- | --- |
| Telegram text and voice intake | Implemented; private chats only; no file writes or content logging (tested) | Done 2026-12-20: live runs in Telegram and a demo video (release `v1.0`) |
| LLM scam-content check | Implemented. 300 messages, 2026-12-20: Claude Haiku 5.5 (the team's bot) accuracy 0.927, 12.4% false alarms (first run 0.917, 16.2%); free router 0.830, 22.9%; rules 0.760. Neither AI setting missed a scam | Fewer false alarms in Kazakh; real messages |
| Voice authenticity model | Open model tropa-voice-mini is the default (not trained by the team): EER 0.019 on everyday recordings and modern TTS, where the team head has 0.354. The team head (0.047 on its own test) stays available with `VOICE_DETECTOR=team`. A retrained team model is shown as a second opinion that does not affect the verdict | Real phone calls and modern Kazakh AI voices |
| About 300 labeled RU/KK/EN messages | 300-message frozen held-out set; current rules: accuracy 0.760, macro F1 0.746 (last clean held-out run: 0.677) | 40 Kazakh labels checked by a team member (warn or not: 33 of 37 agree; exact label: 21 of 40); a second labeler and the Russian labels remain |
| About 15-second response target | Voice path median 11.2 s, 90% within 15 s (no LLM call, no Telegram transfer) | Measure once with the LLM and real Telegram transfer |
| Google Safe Browsing and family mode | Stretch goals; not started | Optional |

The proposal assigns Telegram/API/LLM to Aibyn, data collection and labeling to Arnur, and voice model/transcription/evaluation to Yernur. Those are proposed responsibilities, not evidence that each part or any member's contribution is complete; members must confirm their actual work and commits.

## Milestones

- [x] Bootstrap repository documentation and safe configuration.
- [x] Implement the multilingual rules baseline and structured LLM analysis.
- [x] Implement Telegram long polling and in-memory voice transcription path.
- [x] Add an opt-in experimental local voice-model hook with checksum-pinned weights and a clear unavailable fallback.
- [x] Add a local-only audio evaluation harness that reports aggregate metrics without exposing sample paths or IDs.
- [x] Add a manifest audit for required provenance fields and speaker/source split leakage.
- [x] Add a labeled synthetic pilot set, evaluation script, and unit tests.
- [x] Run the complete test suite in the available Python environment.
- [x] Run the development-pilot baseline and record its initial metrics and limitations.
- [x] Run the initial AI evaluation; record provider, returned model IDs, date, metrics, and errors.
- [x] Run a controlled AI evaluation on the larger frozen held-out set with a fixed model or a clearly defined routing policy (Claude Haiku 5.5, 2026-12-20; `evaluation/text/claude-test-report.json`).
- [x] Train/fine-tune or select a permitted voice authenticity model and evaluate it on a separate split (team WavLM + logistic-regression head; test EER 0.047, `evaluation/audio/team-model-report.json`).
- [x] Evaluate the current research prototype on an approved, frozen, speaker-separated test set, then replace it with the team's own model (LCNN test EER 0.158). On 2026-12-20 an open model replaced the team's as the default, see `DECISIONS.md`.
- [x] Expand and freeze the message test set toward the proposal's ~300 labeled messages; record source, labels, language coverage, and limitations.
- [x] Measure end-to-end latency against the proposal's 15-second target (median 11.2 s, 90% within 15 s, without LLM/Telegram transfer; `evaluation/latency-report.json`).
- [x] Complete the student reflection (2026-12-20).
- [x] Add agent session logs and a demo video, and verify the setup from a fresh clone (2026-12-20: unit tests and the rules evaluation, standard library only, same computer).
- [x] Create the `v1.0` tag and release in the canonical GitHub repository.

## Freeze acceptance checklist

- [x] Fresh setup instructions work from a fresh clone (2026-12-08: new venv; core tests, baseline evaluation and CLI with the standard library only; audio tests after `requirements-audio.txt` with CPU torch. Same Windows machine with FFmpeg already installed, not a separate clean machine).
- [x] Telegram text and voice flow returns verdict, evidence, and action advice (tried by the user in Telegram on 2026-12-20: an AI voice and a live voice were told apart, and a recording without speech was reported as such).
- [x] Optional voice-authenticity signal is evaluated on a documented held-out audio set; don't present the research prototype as team-trained.
- [x] Audio bytes are not persisted by the bot (in-memory download, FFmpeg pipes; `test_handling_messages_writes_no_files_and_logs_no_content`).
- [x] AI evaluation compares the model with the rules baseline on a fixed held-out set (routed free models; `evaluation/text/ai-test-report.json`).
- [x] No keys, tokens, private user messages, or real-person cloned voices are committed (2026-12-08: no `.env` and no API-key/bot-token patterns in any commit; no audio files ever tracked; synthetic clips use off-the-shelf TTS voices (Piper, MMS-TTS, Windows SAPI) and ASVspoof attacks; no real person was cloned, see `evaluation/audio/DATASET.md`).
- [ ] All required course files, honest agent logs, reflection, and member commits are present.
- [x] A reviewer can run tests and evaluation using documented commands (fresh clone reproduced the held-out baseline 0.647 / 0.622; the audio evaluation needs the local dataset, which is not committed).
