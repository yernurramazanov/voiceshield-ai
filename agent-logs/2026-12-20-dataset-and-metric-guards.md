# 2026-12-20 — Tests that guard the datasets and published metrics

Agent: Claude (Claude Code desktop). One session wrote four pull requests and, at the user's request, split them between the GitHub accounts arnuccii and aibynbeibit. The account on a commit shows who published it, not who wrote the code; each member should review and be able to explain their pull requests before the defense.

- Added `tests/test_datasets.py`: complete rows and unique ids, no message repeated within or between pilot, dev and test, the composition of the frozen test set, and saved AI verdicts that belong to the test set.
- The published rules reports (`baseline-pilot-v2`, `baseline-dev-v3`, `baseline-test-v3`) must match what the code produces. All three matched on `main`, so no figure was changed.
- Checked that the guard works: lowering the weight of the code-request cue from 5 to 4 made it fail on all three sets. That change was reverted.

Limit: the repeat check finds copies that differ in case or punctuation, not paraphrases.
