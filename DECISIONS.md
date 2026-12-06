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
