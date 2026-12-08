# 2026-12-09 — Review pass, Kazakh label check, batched AI run

Agent: Claude Code (Claude Opus 5.5). Yernur asked to re-check the project for improvements, run the 300-message AI evaluation in batches of 50, and check the Kazakh messages; token rotation, REFLECTION and the v1.0 tag are left for the end.

- AI run: `evaluate.py` had no way to resume, so a cached batch mode was added. The first batch stopped at 49/300 with HTTP 429 (free daily quota); verdicts are saved and the next run continues.
- Kazakh labels: the agent read the 120 Kazakh test messages against `LABELING.md` without looking at predictions; no clear errors, 5 borderline cases and 1 wording slip are listed in `evaluation/README.md`. While checking the dev set it found 7 link-only messages labeled Safe against the guide and relabeled them.
- Language routing: probing Whisper `base` on FLEURS showed Kazakh speech often guessed as Lithuanian, Azerbaijani or Turkish. Counting Turkic guesses toward Kazakh was chosen on dev and confirmed on test (86.7% → 92.7% of Kazakh clips reach the Kazakh model, 0 Russian clips moved).
- README had stale lines (voice check "off by default", LCNN as the only detector, no video); fixed, and `/start` now mentions video and the AI-voice check. The Kazakh `/start` text was written by the agent and still needs a native-speaker check.
