# 2026-12-08 — First live bot run, reply language, unsure-AI false alarm

Agent: Claude Code (Claude Opus 5.5). Yernur ran the demo in Telegram from his phone.

- Yernur created the bot (the in-app BotFather form first failed with `NEWBOT_BLOCKED`) and chose to paste the bot token and OpenRouter key into the chat because he only had his phone. The agent wrote both into the ignored `.env` without echoing them, checked the token with `getMe` and the key with one CLI request, and started the bot. Both should be rotated after the demo because they are in the chat history.
- Live results: a "relative in trouble" message → Scam 95%; "see you tomorrow at 6 at the cafe" → Suspicious 25% although the rules said Safe and the model's own reasons said "no money or secrets mentioned". The frame text was English while the model's reasons were Russian.
- Changes: localized reply frame (ru/kk/en) by message language, interface language for `/start` and errors; merge rule that keeps Safe when the AI is unsure (< 0.5) and only says Suspicious; prompt no longer nudges toward Suspicious. Tests added for both. Kazakh UI strings were written by the agent and need a native-speaker check.
