# VoiceShield AI — implementation plan

## Goal

Deliver a locally runnable, evaluated messenger-scam warning MVP. The product must analyze text and Telegram voice messages, explain its verdict, protect submitted media from local retention, and include a reproducible evaluation.

## Scope decisions

1. Build the text pipeline and a transparent baseline first.
2. Add an LLM second opinion behind an OpenAI-compatible API configuration; the API key is optional for baseline use and required for AI evaluation.
3. Add Telegram text/voice intake and transient transcription after the analysis core works.
4. Keep the voice-clone detector separate until the team selects a permitted model/dataset and documents how its labels were obtained. Do not clone an identifiable real person's voice.
5. Measure the baseline and model on the same held-out, synthetic multilingual pilot set; expand to at least the proposal's planned ~300 labeled messages before final claims.

## Milestones

- [x] Bootstrap repository documentation and safe configuration.
- [x] Implement the multilingual rules baseline and structured LLM analysis.
- [x] Implement Telegram long polling and in-memory voice transcription path.
- [x] Add a labeled synthetic pilot set, evaluation script, and unit tests.
- [x] Run the complete test suite in the available Python environment.
- [x] Run the development-pilot baseline and record its initial metrics and limitations.
- [ ] Run AI evaluation; record model/provider, date, metrics, and errors.
- [ ] Add the selected voice authenticity model and its evaluation, or explicitly revise the proposal scope with instructors.
- [ ] Complete the student reflection, add remaining agent session logs, README screenshots/demo video, and verify a clean setup.
- [ ] Create the reviewed `v1.0` commit/tag in the canonical GitHub repository.

## Freeze acceptance checklist

- [ ] Fresh setup instructions work from a clean machine.
- [ ] Telegram text and voice flow returns verdict, evidence, and action advice.
- [ ] Audio bytes are not persisted by the bot.
- [ ] AI evaluation compares the model with the rules baseline on a fixed held-out set.
- [ ] No keys, tokens, private user messages, or real-person cloned voices are committed.
- [ ] All required course files, honest agent logs, reflection, and member commits are present.
- [ ] A reviewer can run tests and evaluation using documented commands.
