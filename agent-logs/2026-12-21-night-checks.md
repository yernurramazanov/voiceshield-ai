# 2026-12-21 — Night checks of the voice vote

Agent: Claude (Claude Code desktop), working for Yernur, who asked for these checks to run overnight.

- Wrote `scripts/vote_on_open_voice_set.py` with its condition and committed it before scoring. Ran Aibyn's `collect` (about 40 minutes of downloads), then scored the team head and the open model on 1052 clips, then the remaining clips of the 952-clip comparison in two parallel shards.
- Both main conditions were met. The one-window condition, written earlier for 188 clips, failed on the full sample by three synthetic clips; the agent reported it and did not change the bot.
- Planned a reply-time measurement with Claude. The first attempt ran during the downloads and was discarded. The second showed that the local `.env` points to the free OpenRouter route; the agent did not ask for a Claude key and recorded the free-route times instead.
- Also added a "Differences from the proposal" section to the README.
