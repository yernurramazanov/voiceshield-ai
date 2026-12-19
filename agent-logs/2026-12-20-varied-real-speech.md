# 2026-12-20 — Varied real speech and two retraining rounds

Agent: Claude (Claude Code desktop), working overnight for Yernur, who asked for the project to be improved without further questions. Nothing was merged to main.

- Round 1 (`scripts/varied_speech_experiment.py`): design and rule committed first, then about 3,700 clips collected, features extracted, one head trained. Failed one condition (old-test EER).
- The same run showed that the bot's current head flags many everyday recordings of real people as synthetic. This had not been measured before.
- Round 2 (`scripts/varied_speech_round2.py`): one relaxed condition, fixed and committed before the run, and a new deciding group. Failed both old-test conditions. No third round.
- The bot's head is unchanged. The "synthetic" answer got a false-alarm caveat (ru/kk/en) with a test.
- Mistakes on the way: a wrong FLEURS language key in round 2 (fixed before the run), and a search started over the whole drive (stopped).

Open: the team decides whether everyday recordings matter more than the old test set; the new Kazakh sentence needs a native-speaker check.
