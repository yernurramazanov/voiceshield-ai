# VoiceShield AI

VoiceShield checks a suspicious message before you act on it. The first local MVP accepts text, or a Telegram voice message, transcribes audio, and analyzes the message for scam patterns. It combines a transparent multilingual baseline with an LLM review and returns a verdict, evidence, and a safe next step.

## Current scope

- Text analysis in Russian, Kazakh, and English.
- Telegram long-polling bot for text and voice messages.
- Audio is held in memory for transcription and is not written to disk.
- The rules baseline runs without an API key. LLM analysis uses an OpenAI-compatible API endpoint.
- Voice messages are transcribed locally with Whisper (faster-whisper, CPU) by default, so audio does not leave the machine; an OpenAI-compatible transcription API is an option.
- Optional experimental audio-authenticity signal using a small third-party LCNN model; it is not the team's own trained model and is not proof of identity.

## Run locally

Requires Python 3.11 or later. Core code uses only the Python standard library.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
Copy-Item .env.example .env
```

The example defaults to OpenRouter's free-model router. Create an API key in your OpenRouter account, then set `AI_API_KEY` in `.env`; the router currently selects a compatible free model for each request, so evaluation output records the actual model IDs returned. The free-model route is rate limited (currently up to 50 requests/day on a free account); a full 42-message comparison uses up to 42 requests, so avoid repeating it in the same day. Free model availability and quotas can change. See [OpenRouter free models](https://openrouter.ai/collections/free-models).

The app reads simple `KEY=VALUE` entries from `.env`; existing process environment values take precedence. Never commit `.env` or paste keys into chat. `AI_TRANSCRIPTION_MODEL` is only needed when `TRANSCRIPTION_BACKEND=api`.

Analyze a message with the local baseline:

```powershell
$env:PYTHONPATH = "src"
python -m voiceshield analyze "Срочно сообщите код из SMS, иначе карту заблокируют"
```

Use an LLM for the second opinion:

```powershell
python -m voiceshield analyze --ai "Срочно сообщите код из SMS, иначе карту заблокируют"
```

Start the Telegram bot after setting `TELEGRAM_BOT_TOKEN`, `AI_API_KEY`, and `AI_MODEL`:

```powershell
python -m voiceshield bot
```

### Voice transcription

Voice messages need FFmpeg on `PATH` and the optional dependencies (`python -m pip install -r requirements-audio.txt`). With the default `TRANSCRIPTION_BACKEND=local`, the bot decodes audio through FFmpeg pipes and runs Whisper `small` (int8, CPU) via [faster-whisper](https://github.com/SYSTRAN/faster-whisper). The model (~480 MB) is downloaded once into `models/whisper/` (ignored by Git) when the bot starts; set `WHISPER_MODEL_DIR` to keep it elsewhere. Language detection is restricted to Russian, Kazakh, and English. On an 8-thread laptop CPU a 9-second clip took about 14 s (6 s language detection + 8 s decoding); `WHISPER_MODEL_SIZE=base` is roughly 3x faster but weaker, especially for Kazakh. Set `TRANSCRIPTION_BACKEND=api` and `AI_TRANSCRIPTION_MODEL` to use a remote transcription endpoint instead.

The bot accepts analysis requests only in private chats. Voice bytes stay in memory; the transcript (not the audio) is sent to the configured LLM API, and the media is not persisted. Telegram itself receives the message and may retain pending bot updates for up to 24 hours; the configured AI provider also processes the content under its own current terms.

### Optional experimental voice check

The Telegram bot can run a local voice-authenticity model on voice clips before transcription. It is off by default. To try it:

1. Install FFmpeg and make sure `ffmpeg` is available on `PATH`.
2. Install the optional Python dependencies: `python -m pip install -r requirements-audio.txt`.
3. Set `VOICE_DETECTOR_ENABLED=1` in `.env` and start the bot. On first use, the bot downloads the pinned 3 MB LCNN ONNX weights into `models/voice/`; the model is not committed to Git.

This is a borrowed research prototype based on ASVspoof 2019 LA. Its model card marks the weights research-only and warns that newer generators, noise, and phone audio can reduce accuracy. It has not been evaluated by this team on a held-out audio set or validated for Kazakh/Russian Telegram recordings. Treat the score as an experimental signal only; a human-like score does not identify the speaker or prove authenticity. The prototype does not satisfy the proposal's “our own model” requirement by itself; the team still needs to train/fine-tune and evaluate its model or agree a scope change with instructors. [Model card](https://huggingface.co/FTIMSDeepFake/deepfake-audio-detector).

## Evaluation

Two synthetic multilingual sets, with no real names, phone numbers, audio, or personal messages:

- `data/evaluation.jsonl`: 42-message development pilot. The rules were tuned on it, so it is not a held-out score.
- `data/messages_test.jsonl`: 300-message frozen held-out test set (labeling guide: `evaluation/LABELING.md`). Rules baseline: accuracy 0.647, macro F1 0.622, false-alarm rate 2.9%, scam warning rate 80.8%. Details and per-language results are in `evaluation/README.md`.

Use `--data data/messages_test.jsonl` to score the test set. Reports include false-alarm rate, scam warning rate, per-language metrics and per-message latency.

```powershell
$env:PYTHONPATH = "src"
python -m unittest discover -s tests -v
python scripts/evaluate.py --mode baseline
python scripts/evaluate.py --mode compare
```

The AI run requires `AI_API_KEY` and `AI_MODEL`. `compare` runs one AI request per example and reports accuracy, macro precision/recall/F1, per-class metrics, AI-minus-baseline deltas, and actual model IDs used. The AI comparison on the 300-message test set is pending (it exceeds the free daily request quota).

### Optional audio-model evaluation

The repository does not include audio or a manifest. After assembling a locally stored, licensed/consented test set and creating `evaluation/audio/manifest.jsonl`, follow [the audio evaluation instructions](evaluation/audio/README.md) and run:

```powershell
python -m pip install -r requirements-audio.txt
python scripts/audit_audio_manifest.py --manifest evaluation/audio/manifest.jsonl
python scripts/evaluate_audio.py --manifest evaluation/audio/manifest.jsonl --split test --output evaluation/audio/test-report.json
```

The manifest audit checks that declared speaker, source-recording, and (for synthetic clips) generator groups do not cross splits. The report includes aggregate metrics only and records the pinned model revision. Do not report it as a final score unless the test split is frozen and speakers, source recordings, and synthetic generation conditions are separated from development data. The current third-party research model is not the team's own trained model.

## Project files

- `PLAN.md`: implementation plan and milestones.
- `AGENTS.md`: instructions for coding agents.
- `DECISIONS.md`: scope and design decisions.
- `agent-logs/`: concise record of this bootstrap session; add 2–4 more real session exports/notes.
- `REFLECTION.md`: student-owned draft prompts. Each member must replace the prompts with their own honest account before submission.
- `tests/`: unit tests for the offline behavior.
- `evaluation/audio/README.md`: local audio-evaluation protocol; the dataset and manifest are team-supplied and stay out of Git.

## Privacy and limits

VoiceShield is a warning aid, not proof that a message or voice is authentic. Users should verify requests through a known, separate contact channel. Avoid uploading private or sensitive recordings to an external model unless you have permission and have checked that provider's current data terms. Uploaded voice bytes are not saved by this application.

## Dependencies and credits

The core MVP uses Python's standard library. The optional voice features need NumPy, ONNX Runtime, faster-whisper (OpenAI Whisper weights, MIT license), and FFmpeg. The LLM service (and optional transcription API) is an external API configured by the user; no provider is included or paid for by this repository. The evaluation examples are synthetic and written for this project.

API references: [Telegram Bot API](https://core.telegram.org/bots/api), [OpenAI-compatible chat completions](https://developers.openai.com/api/reference/resources/chat/subresources/completions/methods/create), and [audio transcription endpoint](https://developers.openai.com/api/reference/resources/audio/subresources/transcriptions/methods/create).
