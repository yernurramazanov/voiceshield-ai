# 2026-12-20 — Bot: parallel messages and clear failures

Agent: Claude (Claude Code desktop), the same session as the first round of 2026-12-20. At the user's request the work is split between the GitHub accounts arnuccii and aibynbeibit. The account on a commit shows who published it, not who wrote the code; each member should review and be able to explain their pull requests before the defense.

- Measured with a fake transcriber that takes 1.5 s: a text sent after three voice messages waited 4.5 s for any reaction. With real recordings (median 8.2 s each) that is about 25 s.
- Text now runs in four workers and recordings in one queue. A queued recording still gets its "checking" note at once.
- Limits: 40 messages in work, after which the bot stops asking Telegram for more, and 5 per chat. Chat ids are held in memory only while a message is in work; a test checks that none remain. Nothing new is stored or logged.
- Ctrl-C finishes the messages already received, because Telegram will not send them again.
- A wrong token used to be retried forever; now the bot stops and names the setting. A second running copy is named in the log. "Too many requests" is repeated after the pause Telegram asks for. A file over the size limit gets its own answer instead of "try again later".
- Tested with a fake Telegram and the real polling loop; no live bot token was available.

Open: four new Kazakh and Russian sentences; the Kazakh ones need a native-speaker check.
