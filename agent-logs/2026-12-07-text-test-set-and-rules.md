# 2026-12-07 — Held-out text test set and rule revision

Agents: Claude Code (Opus, planning, rule changes, tests, review, commits) and Gemini via Antigravity CLI (`agy`, test-set author). Human: Yernur (direction, approvals).

## What was done

1. Claude wrote `evaluation/LABELING.md` (label definitions, hard negatives, placeholder rules).
2. Gemini was given a prompt that allowed reading only `LABELING.md` and writing only `data/messages_test.jsonl`; it was explicitly told not to open `src/`, `scripts/`, `tests/` or the pilot set, and not to run commands or commit. Requested size and mix: 300 rows, ru 120 / kk 120 / en 60, Scam 40% / Suspicious 25% / Safe 35%, at least half of Safe with trigger words in harmless context.
3. Claude validated the output: 300 valid JSON rows, the requested counts exactly, no duplicates, no overlap with the pilot, no phone-number-like strings; spot-checked a random sample of 14 rows across languages. The set was committed before any evaluation on it.
4. In parallel, Claude revised the rules using only pilot errors (code request alone → Scam; separate remote-access/install cue; callback, lost-phone and extra ru/kk/en phrasings). A first attempt to apply the edits through a shell heredoc with the system Python silently failed because Cyrillic in stdin was not read as UTF-8; the edits were reapplied with the file-edit tool.
5. Added false-alarm rate, scam warning rate, exact Scam recall, per-language metrics and latency to `scripts/evaluate.py`, with unit tests; added rule tests for code requests, remote access and hard negatives. 37 tests pass.

## Results

Pilot (tuned on): 1.0 accuracy. Held-out test (not tuned on): accuracy 0.647, macro F1 0.622, false alarms 2.9%, scam warning rate 80.8%, exact Scam recall 0.392. See `evaluation/README.md`.

## Open

- Human review of Gemini's labels, especially Kazakh.
- AI-mode run on the 300-message set (needs a key with enough quota; the key is never read by the agents).
