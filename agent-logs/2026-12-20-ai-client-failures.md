# 2026-12-20 — AI client: provider failures and unsafe advice

Agent: Claude (Claude Code desktop). One session wrote four pull requests and, at the user's request, split them between the GitHub accounts arnuccii and aibynbeibit. The account on a commit shows who published it, not who wrote the code; each member should review and be able to explain their pull requests before the defense.

- Found by feeding bad answers to the client on `main`: an HTML error page raised `JSONDecodeError` and a dropped connection raised `RemoteDisconnected`. `scripts/evaluate.py` catches only `RuntimeError`, so either would have crashed a batched AI run instead of stopping it cleanly. Every provider failure is now a `RuntimeError`.
- `null` in the model's answer was shown to the user as "None". Missing advice now uses the fixed text in the message's language.
- The model's advice is dropped if it contains a web address, @username or phone number, because the analyzed message can ask the model to pass on a contact. Reasons may still quote a suspicious link.
- `python -m voiceshield` prints one error line and exits with 1 instead of a traceback.
- The prompt, the merge rule and the labels are unchanged, so the saved AI verdicts stay valid. Tested with fake responses only; no API key was used.
