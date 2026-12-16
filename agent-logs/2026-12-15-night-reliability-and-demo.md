# 2026-12-15 — Night session: bot reliability, unseen Russian voices, demo kit

Agent: Claude (Claude Code desktop), working for Yernur. Plan agreed in chat before the run; nothing merged to `main`.

## What was done

- AI test run: batch 3 stopped at 127/300 on a free-model reply with no JSON object; a second run used the rest of the day's quota (148/300). Batch 4 is scheduled after the 00:00 UTC reset.
- That stop showed a real bot problem: the same failure in the bot gave the user "could not analyze". Added a rules fallback with a visible note, a "⏳ checking" note edited into the verdict, and polling backoff. 86 tests pass.
- Unseen Russian voices: new `scripts/unseen_voice_check_ru_kk.py`. Piper irina 95.8%, SAPI Irina 100%.
- Silero TTS models were downloaded to `D:\voiceshield-cache\silero` for an unseen Kazakh/Russian generator, but loading them runs code bundled in the model file; the agent's auto-mode safety check blocked it. Not used; the user can decide.
- Retraining was not attempted: the unseen ru voices that could be generated offline are already caught, so there was no training data that matches the real gap (modern online TTS such as the rugpt.io clip from the user's manual test).
- Demo kit in `demo/`, with a dry run through the local pipeline.

## Problems

- `git push` and `gh pr edit` failed with 403: the active `gh` account on this machine is not the repository owner. Commits are local on `feat/progress-message` and `feat/night-2026-12-15` until the user switches the account.
