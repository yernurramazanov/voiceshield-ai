# 2026-12-20/21 — The team's model next to the open one

Agent: Claude (Claude Code desktop), working for Yernur, who asked for the team's model to be used as the second one.

- Took the head-loading code from closed pull request 26 (commit kept with its author) and added a second line to the voice answer, a "models disagree" note, a setting and tests.
- Chose the "not sure" range on dev and dev2 only; nothing was retrained.
- The agent first told Yernur that this would add about 1 s; measured on this laptop it is 2-3 s.
- A timing script planned for 80 clips ran longer than two minutes and stopped itself after 46 clips.

21 December: Yernur asked whether the team model alone would be enough. Both models were scored on the same clips with a rule committed first. The sample was cut from 952 to 200 clips at Yernur's request, before any result was seen. Answer by the rule: no.

Then Yernur asked for a 51/49 vote with the team's model as the main one. The agent committed the formula, computed the vote on the saved scores and replaced the second opinion by the vote. It was run through the bot's code on six real and synthetic clips.

Yernur then asked for faster replies. The agent timed each part, kept three speedups (parallel voice check, 3 encoder layers, one window for the open model; the last with a condition committed first) and dropped two. An 8 s clip went from 19-24 s to about 12-13 s.

Open: a larger check on other sources, a faster reply, and a native-speaker check of the Kazakh phrases.
