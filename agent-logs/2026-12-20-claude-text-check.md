# 2026-12-20 — Claude for the text check

Agent: Claude (Claude Code desktop), published from the account aibynbeibit.

- The user put a Claude API key into the local `.env` and asked to use it if it works.
- Added Anthropic's Messages API to the client with the standard library only, and committed the adoption rule before the first paid request.
- Result: better overall than the free router, but Russian false alarms rose from 5 to 7 of 42, which the rule did not allow. The user was told and decided to switch the bot to Claude anyway.
- Mistake: before the provider was known, the agent sent the new key to OpenRouter in two status requests. OpenRouter refused it. The user was told and advised to replace the key. The client now refuses to send a Claude key to another address, and the setup check reports the mismatch.
