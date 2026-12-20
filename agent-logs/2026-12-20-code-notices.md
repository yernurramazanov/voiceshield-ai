# 2026-12-20 — Rules: real code messages are not scams

Agent: Claude (Claude Code desktop), the same session as the first round of 2026-12-20. At the user's request the work is split between the GitHub accounts arnuccii and aibynbeibit. The account on a commit shows who published it, not who wrote the code; each member should review and be able to explain their pull requests before the defense.

- Found by typing ordinary bank SMS into the rules: all nine ru/kk/en notices and family warnings ("never tell anyone your code") were Scam.
- The first version read "если не сообщите код" ("if you do not tell us the code") as a warning. Only imperative forms count now, and threats have their own tests.
- It also missed "не говори"; the test with a message to a parent caught that.
- Checked against the previous rules on all 492 dataset messages: no verdict changed.
- Also closed two gaps left open by the first round: spaced-out letters and "0" or "@" used as a letter.

Open: "Your code is 4821. Do not share it with anyone else, text it to me" is Safe, as it was before this change. Kazakh forms need a native-speaker check.
