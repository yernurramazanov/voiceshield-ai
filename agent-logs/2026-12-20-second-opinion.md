# 2026-12-20 — The team's model as a second opinion

Agent: Claude (Claude Code desktop), working for Yernur, who asked for the team's model to be used as the second one.

- Took the head-loading code from closed pull request 26 (commit kept with its author) and added a second line to the voice answer, a "models disagree" note, a setting and tests.
- Chose the "not sure" range on dev and dev2 only; nothing was retrained.
- The agent first told Yernur that this would add about 1 s; measured on this laptop it is 2-3 s.
- A timing script planned for 80 clips ran longer than two minutes and stopped itself after 46 clips.

21 December: Yernur asked whether the team model alone would be enough. Both models were scored on the same clips with a rule committed first. The sample was cut from 952 to 200 clips at Yernur's request, before any result was seen. Answer by the rule: no.

Open: measure the full reply time, and have the Kazakh phrases checked.
