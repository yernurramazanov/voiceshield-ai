# 2026-12-20 — Captions, hidden links and recordings without words

Agent: Claude (Claude Code desktop). One session wrote four pull requests and, at the user's request, split them between the GitHub accounts arnuccii and aibynbeibit. The account on a commit shows who published it, not who wrote the code; each member should review and be able to explain their pull requests before the defense.

- Found by sending fake updates to the bot on `main`: photo captions were answered with "unsupported", a video caption was ignored, a link hidden behind "click here" was never seen (verdict Safe), and when no speech was recognized the reply was a plain error even if the voice model had a score.
- All four are handled now. The reply says when only a caption was checked, or when the content of a recording was not checked. A recording without recognized words never gets a Safe verdict.
- `/help` answers like `/start` instead of being analyzed as a message.
- Tested with fake Telegram updates only; no live bot token was available.

Open: the three new Kazakh sentences were written by the agent and need a native-speaker check.
