# 2026-12-20 — Rules: disguised letters and a slow pattern

Agent: Claude (Claude Code desktop). One session wrote four pull requests and, at the user's request, split them between the GitHub accounts arnuccii and aibynbeibit. The account on a commit shows who published it, not who wrote the code; each member should review and be able to explain their pull requests before the defense.

- Found by probing the rules on `main`: "Скажите кoд из cмc" with Latin look-alikes was Safe, and so was the same sentence with zero-width characters.
- Found the same way: the Kazakh amount pattern `\d[\d\s]*\s*` backtracked cubically. A 1,601-character message of digits and spaces took 8.9 s on this laptop, and a Telegram message may be 4,096 characters. The bot handles messages one at a time, so one such message would block everyone. Now the slowest of 256 hostile 4,096-character inputs takes 0.15 s.
- Dev, test and pilot metrics are identical before and after. No cue or weight was tuned; the evasion figures use the dev set only.

Open: spaced-out letters and digits used as letters still pass.
