# 2026-12-20 — Fewer false alarms from the AI (in progress)

Agent: Claude (Claude Code desktop), published from the account aibynbeibit.

- Goal: the AI + rules mode warned about 24 of 105 Safe test messages, above all in Kazakh.
- `AI_MODEL` may now name several models, tried in order. The bot's default and prompt are unchanged.
- `scripts/compare_ai_settings.py` compares the current setting with a proposal on 75 dev messages. The adoption rule was committed before the first request.
- Round 1 (three named models, smallest first, new prompt) was stopped after 17 messages: the AI alone called 2 of 4 Suspicious messages Safe, the current setting none. It answered faster (median 6 s against 14 s). Figures: `evaluation/text/ai-settings-dev-round1.json`.
- Round 2 (larger models first, one more sentence in the prompt) was written down after seeing those 17 messages and before its first request. 2 of 75 messages are answered.
- The free quota is about 50 requests a day and is shared with the running bot, so the comparison needs several days.

Open: finish round 2; if it passes the rule, change the bot and run the 300-message test set once.
