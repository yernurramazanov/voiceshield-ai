# 2026-12-19 — "Not sure" voice answers and GitHub Actions

Agent: Claude (Claude Code desktop), working for Yernur, who approved both items in chat.

- AI test run continued first: 298 of 300 verdicts saved.
- Added `scripts/voice_uncertain_band.py`; the bound (0.29) follows a rule fixed before looking at scores and uses dev only.
- The bot now answers "not sure" for scores from 0.29 to the threshold and adds a caveat to human-like answers (ru/kk/en). Tests added for the band, the texts and the unchanged scam verdict.
- Added `.github/workflows/tests.yml`.

Open: the rugpt.io clip still scores below the band; the new Kazakh texts need a native-speaker check.
