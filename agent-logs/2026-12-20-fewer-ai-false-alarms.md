# 2026-12-20 — Fewer false alarms from the AI (stopped)

Agent: Claude (Claude Code desktop), published from the account aibynbeibit.

- Goal: the AI + rules mode warned about 24 of 105 Safe test messages, above all in Kazakh.
- `AI_MODEL` may now name several models, tried in order. The bot's default and prompt are unchanged.
- `scripts/compare_ai_settings.py` compares the current setting with a proposal on 75 dev messages. The adoption rule was committed before the first request.
- Round 1 (three named models, smallest first, new prompt) was stopped after 17 messages: the AI alone called 2 of 4 Suspicious messages Safe, the current setting none. It answered faster (median 6 s against 14 s). Figures: `evaluation/text/ai-settings-dev-round1.json`.
- Round 2 (larger models first, one more sentence in the prompt) was written down after seeing those 17 messages and before its first request. 3 of 75 messages were answered.
- The free quota is about 50 requests a day and is shared with the running bot, so the comparison needs several days.

Stopped on 2026-12-20: the user decided to finish the project without this comparison, because the free quota would stretch it over about 12 days. Round 2 has no result. The bot keeps its setting.
