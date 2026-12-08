# VoiceShield AI — implementation plan

## Goal

Deliver a locally runnable, evaluated messenger-scam warning MVP. The product must analyze text and Telegram voice messages, explain its verdict, protect submitted media from local retention, and include a reproducible evaluation.

## Scope decisions

1. Build the text pipeline and a transparent baseline first.
2. Add an LLM second opinion behind an OpenAI-compatible API configuration; the API key is optional for baseline use and required for AI evaluation.
3. Add Telegram text/voice intake and transient transcription after the analysis core works.
4. Keep the voice-clone detector separate until the team selects a permitted model/dataset and documents how its labels were obtained. Do not clone an identifiable real person's voice.
5. Measure the baseline and model on the same held-out, synthetic multilingual pilot set; expand to at least the proposal's planned ~300 labeled messages before final claims.

## Proposal trace and current state (2026-12-07)

| Proposal item | Current state | Next evidence needed |
| --- | --- | --- |
| Telegram text and voice intake | Implemented; private chats only | Run once with a real bot token and record a short demo |
| LLM scam-content check | Implemented; initial 42-item comparison run recorded | Run a controlled comparison on the larger frozen held-out set |
| Voice authenticity model | Optional third-party research LCNN is wired into Telegram; no team model or real-audio evaluation yet | Install optional dependencies, test with permitted audio data, then train/fine-tune and evaluate the team's model or confirm a scope change |
| About 300 labeled RU/KK/EN messages | Current set is a small synthetic development pilot | Build and independently review a larger held-out set; document labeling and split procedure |
| About 15-second response target | Not measured | Measure text and voice paths separately, with provider/model and sample count |
| Google Safe Browsing and family mode | Stretch goals; not started | Keep out of MVP until core evaluation and voice scope are resolved |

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
- [ ] Run a controlled AI evaluation on the larger frozen held-out set with a fixed model or a clearly defined routing policy.
- [x] Train/fine-tune or select a permitted voice authenticity model and evaluate it on a separate split (team WavLM + logistic-regression head; test EER 0.047, `evaluation/audio/team-model-report.json`).
- [x] Evaluate the current research prototype on an approved, frozen, speaker-separated test set, then replace it with the team's own model (LCNN test EER 0.158; team model is now the default).
- [x] Expand and freeze the message test set toward the proposal's ~300 labeled messages; record source, labels, language coverage, and limitations.
- [x] Measure end-to-end latency against the proposal's 15-second target (median 11.2 s, 90% within 15 s, without LLM/Telegram transfer; `evaluation/latency-report.json`).
- [ ] Complete the student reflection, add remaining agent session logs, README screenshots/demo video, and verify a clean setup.
- [ ] Create the reviewed `v1.0` commit/tag in the canonical GitHub repository after the above evidence exists.

## Freeze acceptance checklist

- [ ] Fresh setup instructions work from a clean machine.
- [ ] Telegram text and voice flow returns verdict, evidence, and action advice.
- [x] Optional voice-authenticity signal is evaluated on a documented held-out audio set; don't present the research prototype as team-trained.
- [ ] Audio bytes are not persisted by the bot.
- [ ] AI evaluation compares the model with the rules baseline on a fixed held-out set.
- [ ] No keys, tokens, private user messages, or real-person cloned voices are committed.
- [ ] All required course files, honest agent logs, reflection, and member commits are present.
- [ ] A reviewer can run tests and evaluation using documented commands.
