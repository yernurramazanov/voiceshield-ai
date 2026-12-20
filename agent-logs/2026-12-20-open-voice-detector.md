# 2026-12-20 — Open AI-voice detector

Agent: Claude (Claude Code desktop), published from the account aibynbeibit.

- The user sent an AI-generated clip to the running bot and got "more likely human". The agent first prepared code for Yernur's round-2 head (draft PR 26). The user then asked not to wait for it and to add an open model.
- Looked through open detectors on Hugging Face and their published results, took two small enough for a laptop, and wrote the adoption rule before scoring them.
- Collected 1,052 short clips: 1,012 from public data sets and 40 Kazakh ones made with MMS. 33 were too quiet for the bot to score and were left out for every model.
- Checked the ported network against published scores and ran the whole voice path on four clips with the rules only.
- Problems on the way: some data set parts were far larger than expected, so only small parts were used. The clips were collected with a draft of the committed script; the committed `collect` command itself was not rerun.

Open: live test in Telegram; phone calls; a modern Kazakh AI voice; the Kazakh sentence.
