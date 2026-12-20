# 2026-12-20 — Setup check and tolerant .env loading

Agent: Claude (Claude Code desktop), the same session as the first round of 2026-12-20. At the user's request the work is split between the GitHub accounts arnuccii and aibynbeibit. The account on a commit shows who published it, not who wrote the code; each member should review and be able to explain their pull requests before the defense.

- Found by loading a `.env` with a byte order mark, which Windows PowerShell 5.1 adds with `-Encoding utf8`: the first setting was skipped without a message. A UTF-16 file ended in a traceback. Comments after a value became part of the value.
- All three are handled. The error for a wrong encoding never quotes the file, because it holds keys.
- Added `python -m voiceshield check`: an offline list of what is set up and what is missing. It says only whether a key is set, never its value, and loads no model.
- Run for real on a machine without FFmpeg and speech packages; the "everything ready" case is covered by tests with fakes only.

Limit: the check does not contact Telegram or the AI provider, so it cannot tell whether a key is valid.
