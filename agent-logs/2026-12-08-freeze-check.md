# 2026-12-08 — Merge of PR #3/#4 and freeze-checklist verification

Agent: Claude Code (Claude Opus 5.5). Requested and approved by Yernur.

## What was done

- After Yernur approved, merged PR #3 (text test set) and PR #4 (team voice model, latency) into `main`. The only conflict was in `DECISIONS.md`, where both PRs had added sections. Both sections were kept, in date order.
- Fresh-clone check: cloned `main` from GitHub into a separate folder and created a new venv.
  - With only the standard library: the tests pass (audio tests skipped), the CLI works, and `scripts/evaluate.py --mode baseline --data data/messages_test.jsonl` gives the recorded 0.647 accuracy and 0.622 macro F1.
  - After installing CPU torch and `requirements-audio.txt`, all but 3 tests run. Those 3 need `soundfile` from `requirements-train.txt`; their skip message wrongly named the audio requirements and was corrected.
- Secret scan: searched every commit, by filename, for patterns of OpenRouter/OpenAI/Google/Hugging Face/GitHub/Groq keys and Telegram bot tokens; no values were printed. There were no matches, and `.env` was never tracked. `.env.example` has empty `AI_API_KEY` and `TELEGRAM_BOT_TOKEN`. No audio file was ever committed.
- Privacy audit of `src/`:
  - The bot downloads voice into memory, decodes it through FFmpeg pipes, and prints only fixed status lines and exception type names.
  - The only file write is the checksum-verified LCNN weight download.
  - Added a test that handles a text and a voice message in an empty temporary folder. It asserts that no file is created and that nothing is printed.
- Updated the PLAN trace table, which still described the state before the team model, and marked the checklist items verified above. Each item notes what was actually checked; for example, the setup check ran on the same machine, not a separate clean one.

## Not done (needs the team)

- Real Telegram run and demo video (needs a bot token).
- AI run on the 300-message set (needs API quota).
- Human check of the Kazakh labels.
- REFLECTION.md: each member writes their own.
- `v1.0` tag.
