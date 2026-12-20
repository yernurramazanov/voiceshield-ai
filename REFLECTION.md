# Team reflection

The individual parts are the members' own written answers, translated into English and lightly edited. The first three sections were put together from those answers, the commits and the notes in `agent-logs/`. A Claude Code session did the translating, checking and assembling.

## What we delegated

Most of the code in this repository was written by coding agents, and the commits and session notes say so.

- **Codex (7 December):** the first documentation, the first version of the bot with its tests, the free AI route, the first voice detector, and the audio evaluation scripts.
- **Claude Code (7–20 December):** speech-to-text, the voice data set and our own voice model, the rules, reliability fixes, tests, experiments, and the switch to Claude for the text check.
- **Gemini (7–8 December):** reviews of the transcription and voice-model code, and the text of our 300 test and 150 development messages.

Our part was choosing directions, approving changes, trying the bot in Telegram, deciding which results to accept, and labeling a sample of the Kazakh messages. The code of 20 December was written by one Claude Code session and published from Arnur's and Aibyn's accounts, so the number of commits does not show who did what.

## Where the agents helped and where they failed

**Helped.** The agents gave us a working version on the first day, which we could then test and improve. Gemini's review found that our voice model was trained on sound prepared differently from the sound the bot receives; this was fixed before training. Claude Code found that replacing Cyrillic letters with similar Latin ones made a scam message look Safe to the rules.

**Failed.**

- The first voice detector passed its tests but had never worked on real audio. The tests used a fake model. This came out only when real audio files were run through it.
- Our own voice model did well on our test set but rated a modern AI voice as human in a manual test. Several attempts to retrain it failed the conditions we had written down in advance, so we rejected them. In the end we replaced it with an open model that we did not train.
- Claude Code sent a new API key to the wrong provider before checking which service it belonged to. The program now refuses to do this.
- After the switch to Claude, the bot explained some Russian and Kazakh messages in English until the prompt named the language.

## What we learned

- **Passing tests is not enough.** The most important voice problems were found with real audio files and in Telegram.
- **Write the condition before the result.** This made it easier to reject experiments that looked good in one number and worse in another. We broke such a rule once: Claude Haiku 5.5 was switched on although false alarms on Russian messages had risen from 5 to 7 of 42. This is recorded in `DECISIONS.md`.
- **A good figure has limits.** The bot gave the right label to 92.7% of our 300 test messages, in a second run on that set (91.7% in the first). The messages were written by an AI, so this says little about real conversations.
- **Labels are a judgement.** In the human check of 40 Kazakh messages, the reviewer and the saved labels agreed on whether to warn in 33 of 37 decided cases, but on the exact label in only 21 of 40. The line between Suspicious and Scam is hard to draw.

Next time we would test with real voice messages from the first version, and check the text analysis on real conversations, with permission.

## Individual contributions

### Yernur

I created the bot and was the first to try it from a phone. My work was mainly the voice model, the test data and the experiments. Through Claude Code I delegated the preparation of speech-to-text and the voice experiments. When I noticed in Telegram that the bot took a synthesized voice for a live one, I suggested reconsidering the choice of model. We rejected several experiments because they did not meet the conditions set in advance. I trust the result of 92.7% within our own test set, but I would like to check it on real conversations. At the defense I can show `DECISIONS.md` and explain why the team moved to Claude.

Evidence: pull requests 2–16; `agent-logs/2026-12-08-bot-languages.md`, `2026-12-16-mlaad-experiment.md`, `2026-12-20-varied-real-speech.md`.

### Aibyn

I was responsible for launching the first version of the bot and for the initial structure of the project. I used Codex to prepare the documentation, the tests and the first implementation. It was important to me to have a working version that could be developed and checked further. Later, limits of the first voice detector appeared although the first tests passed. This showed me how important it is to check with real voice messages. The code of 20 December was prepared by Claude Code, so I note the use of the agent separately when I talk about my contribution. At the defense I would show the first version of the bot and explain how it became the basis of the team's further work.

Evidence: commits `8d58679` to `62d0961` of 7 December; `agent-logs/2026-12-07-bootstrap.md`, `2026-12-07-voice-prototype.md`.

### Arnur

My main work was the quality of the data and checking the results. I used an agent's help to prepare the audio evaluation script and the check of the recordings list. The most important part was checking that the same speakers and generators do not appear in both training and test. I personally labeled 40 Kazakh messages and explained some of my decisions. While labeling, I paid attention to how clearly a suspicious message can be told from a scam. The code and documentation of 20 December were prepared by Claude Code, so I see my personal contribution first of all in the manual labeling. At the defense I can show the labeled messages and explain why I chose particular categories.

Evidence: commits `fbc2f57`, `491e739`, `fec0503`; `evaluation/text/kazakh-human-review.json`; `agent-logs/2026-12-20-kazakh-human-review.md`.
