# VoiceShield AI

VoiceShield checks a suspicious message before you act on it. The local MVP accepts text, Telegram voice messages, videos and round video notes; it transcribes the sound locally, checks the voice for signs of speech synthesis with two models that vote, our own and an open one, and analyzes the content for scam patterns. It combines a transparent multilingual baseline with an LLM review and returns a verdict, evidence, and a safe next step.

**Demo:** [video, 2.5 minutes](https://github.com/yernurramazanov/voiceshield-ai/releases/download/v1.0/voiceshield-demo.mp4), recorded in Telegram on 2026-12-20, with captions in Russian and English. It shows text, voice, an AI voice and a video note, and one false alarm.

## Current scope

- Text analysis in Russian, Kazakh, and English.
- Telegram long-polling bot for text, voice messages, videos and video notes (their sound track). Replies follow the message language (ru/kk/en); `/start` and errors follow the sender's Telegram interface language.
- Captions of photos, files and videos are checked as text, together with the addresses hidden behind "click here" links. Pictures and files themselves are not analyzed, and the reply says so.
- If no words can be recognized in a recording, the bot reports the voice score and states that there is no verdict on the content.
- Audio is held in memory for transcription and is not written to disk.
- The rules baseline runs without an API key. LLM analysis uses an OpenAI-compatible API endpoint.
- Voice messages are transcribed locally with Whisper (faster-whisper, CPU) by default, so audio does not leave the machine; an OpenAI-compatible transcription API is an option.
- Voice authenticity check, on by default, by a vote of two models: the team's own (WavLM encoder + logistic regression, 51%) and the open tropa-voice-mini (49%), which the team did not train. A single model can be chosen instead (`VOICE_DETECTOR`). The score is a warning signal, not proof of identity.

**Known limits.** With Claude Haiku 5.5, the bot flagged 13 of 105 safe test messages (12%) and missed none of the 120 scams; with the free models it flagged 24 (23%), above all in Kazakh; the rules alone flag 7 but miss 6 scams. The AI cannot lower a warning by the rules, so a friendly message with money, a link and the word "urgent" can be called Scam, as the demo shows. No real phone calls and only one older Kazakh AI voice were tested. The Kazakh wording still needs a native-speaker check.

## Run locally

Requires Python 3.11 or later. Core code uses only the Python standard library.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
Copy-Item .env.example .env
```

The example defaults to OpenRouter's free-model router. Create an API key in your OpenRouter account, then set `AI_API_KEY` in `.env`; the router currently selects a compatible free model for each request, so evaluation output records the actual model IDs returned. The free-model route is rate limited (currently up to 50 requests/day on a free account); a full 42-message comparison uses up to 42 requests, so avoid repeating it in the same day. Free model availability and quotas can change. See [OpenRouter free models](https://openrouter.ai/collections/free-models).

The team's own bot uses Claude instead (since 2026-12-20): set `AI_BASE_URL=https://api.anthropic.com/v1`, `AI_MODEL=claude-haiku-5-5` and a Claude Console key. This is paid, about $0.0002 per message. A key is never sent to an address of another provider.

The app reads simple `KEY=VALUE` entries from `.env`; existing process environment values take precedence. Never commit `.env` or paste keys into chat. `AI_TRANSCRIPTION_MODEL` is only needed when `TRANSCRIPTION_BACKEND=api`.

See what is ready on this machine and what is still missing (offline; it downloads nothing and never prints your keys):

```powershell
$env:PYTHONPATH = "src"
python -m voiceshield check
```

Analyze a message with the local baseline:

```powershell
$env:PYTHONPATH = "src"
python -m voiceshield analyze "Срочно сообщите код из SMS, иначе карту заблокируют"
```

Use an LLM for the second opinion:

```powershell
python -m voiceshield analyze --ai "Срочно сообщите код из SMS, иначе карту заблокируют"
```

A server error, a dropped connection or an unreadable AI answer is retried once; the retry counts toward the daily quota. Quota, key and timeout errors are not retried.

Start the Telegram bot after setting `TELEGRAM_BOT_TOKEN`, `AI_API_KEY`, and `AI_MODEL`:

```powershell
python -m voiceshield bot
```

While a message is being checked, the bot shows a short "⏳ checking" note and then replaces it with the verdict. If the AI provider fails (daily free quota used up, network error, or a reply that is not valid JSON), the bot gives the rules verdict and says that only the rules were used, instead of no verdict. If the connection to Telegram drops, the bot retries with growing pauses (3 s up to 60 s) and keeps running; a rejected token stops it with an explanation.

Text messages are answered in parallel. Recordings are processed one at a time in their own queue, because the speech models use the whole CPU, so text never waits for them. One chat can have up to 5 messages in work. Ctrl-C finishes the messages already received.

`demo/README.md` has a ready script and synthetic messages for recording a demo video.

### Voice transcription

Voice messages need FFmpeg on `PATH` and the optional dependencies (`python -m pip install -r requirements-audio.txt`). With the default `TRANSCRIPTION_BACKEND=local`, the bot decodes audio through FFmpeg pipes and runs Whisper `small` (int8, CPU) via [faster-whisper](https://github.com/SYSTRAN/faster-whisper). The model (~480 MB) is downloaded once into `models/whisper/` (ignored by Git) when the bot starts; set `WHISPER_MODEL_DIR` to keep it elsewhere. Language detection is mapped onto Russian, Kazakh, and English. The language is detected with the smaller `base` model (`WHISPER_DETECT_MODEL_SIZE`, ~140 MB extra), which chose ru/kk/en as reliably as `small` at a third of the time; decoding is greedy with no temperature fallback, which had made single clips take up to 99 s.

**Latency** (`python scripts/measure_latency.py`, 30 test clips of 8 s, 8-thread laptop CPU i5-8265U, models preloaded, rules verdict, no Telegram transfer or LLM call): median 8.2 s, p95 10.8 s, slowest 12.1 s per voice message; all 30 finish within the proposal's 15 s target (2026-12-09, with the Kazakh model; before it: median 11.2 s, p95 18.3 s, 90% within target). Transcription is most of it (median 7.3 s), the voice model takes 2.1 s. Report: `evaluation/latency-report.json`.

These figures were measured with the first team voice model alone. **With today's two voting models a voice reply takes about 12-13 s for an 8 s clip** (three clips after a warm-up, 2026-12-21, i5-8265U, rules verdict, no LLM call; before the speedups below it was 19-24 s). Speedups: the voice check runs while the speech is transcribed, our encoder computes only the 3 layers its head reads (same scores), and the open model scores the middle 6 s once instead of up to three windows. Earlier measurement of the open model alone: it needs about 4 s more for an 8 s clip: four clips took 7.5–13 s on an i7-9750H, and the first one after a start 20 s.

**Transcription quality limit.** On 40 held-out test messages read by TTS voices (`scripts/asr_verdict_check.py`, `evaluation/asr-verdict-check.json`), Whisper `small` had a median word error rate of 31% for Russian but about 93% for Kazakh. The rules verdict on the transcript matched the verdict on the original text for 90% of Russian and only 70% of Kazakh messages. `base` was worse (80% / 60%). **Kazakh model (2026-12-08).** Speech detected as Kazakh is now decoded by a Kazakh-tuned Whisper base ([akuzdeuov/whisper-base.kk](https://huggingface.co/akuzdeuov/whisper-base.kk), Apache-2.0). Prepare it once with `python scripts/compare_kazakh_asr.py --prepare --only akuzdeuov-base-kk` (~300 MB into `models/whisper-kk/`, ignored by Git); without it the bot falls back to `small`. On 40 real Kazakh FLEURS test recordings its median word error rate is 0.11 versus 0.77 for `small`, at about 2 s instead of 8 s per clip; on the 20 TTS-read Kazakh messages it is 0.28 versus 0.91 and the rules verdict matches the original for 80% versus 50% (`evaluation/kazakh-asr-comparison.json`, three Kazakh models compared). Kazakh speech that the `base` detector assigns to a related Turkic language (Tatar, Kyrgyz, Azerbaijani, Turkish...) is now also routed to the Kazakh model: on 150 real Kazakh FLEURS test clips 92.7% reach it, up from 86.7%, and no Russian clip was sent to it (`evaluation/kazakh-language-routing.json`). Limits: the rest still go to `small`; the model card names KSC2 as training data, and we cannot rule out that it also saw FLEURS, so the FLEURS figure may be optimistic. Re-run through the bot's own pipeline on the same 40 TTS-read messages (2026-12-09, current rules): the rules verdict on the transcript matches the original for 85% of Kazakh messages (Whisper `small` alone: 55%; median word error rate 0.25 vs 0.89) and 80% of Russian ones, the same as `small` (the 90% above was measured with the earlier rules; `evaluation/asr-verdict-check.json`). Set `TRANSCRIPTION_BACKEND=api` and `AI_TRANSCRIPTION_MODEL` to use a remote transcription endpoint instead.

The bot accepts analysis requests only in private chats. Voice bytes stay in memory; the transcript (not the audio) is sent to the configured LLM API, and the media is not persisted. Telegram itself receives the message and may retain pending bot updates for up to 24 hours; the configured AI provider also processes the content under its own current terms.

### Voice authenticity check

The Telegram bot scores voice clips (and the sound of videos) for signs of synthetic speech before transcription. It needs:

1. Install FFmpeg and make sure `ffmpeg` is available on `PATH`.
2. Install the optional Python dependencies: `python -m pip install -r requirements-audio.txt`.
3. Start the bot; the voice check is on by default (`VOICE_DETECTOR_ENABLED=0` turns it off). By default (`VOICE_DETECTOR=vote`) two models vote, see below. `VOICE_DETECTOR=open` uses only [tropa-voice-mini](https://huggingface.co/wasitaigeneratedcom/ai-voice-detector-small), an open model by wasitaigenerated.com (Apache-2.0, **not trained by us**); its 1.3 GB file is downloaded once, from a pinned revision with a pinned checksum, when the bot first starts. `VOICE_DETECTOR=team` uses our own first model: a frozen, revision-pinned WavLM Base Plus encoder (downloaded into `models/hf/` on first use) and a logistic-regression head trained by the team (`src/voiceshield/models/voice_head.json`, committed), which scores up to five 4-second windows.

**Two models vote (default since 2026-12-21).** Our own model has 51% of the vote: WavLM features and a logistic-regression head that the team retrained on everyday recordings and modern TTS (`src/voiceshield/models/voice_head_vote.json`). tropa-voice-mini has 49%. Each score is put on a common scale where 50% is that model's threshold, and the result is the weighted mean, so the surer model wins and ours decides a tie (`src/voiceshield/voice_vote.py`). The reply shows the result and both votes. If one model is missing, the other answers alone.

| Same 188 clips | Real voices flagged (of 82) | AI voices caught (of 106) | AI voices called human |
| --- | --- | --- | --- |
| **Vote 51/49** | 0 | 104 | 0 |
| Our model alone | 6 | 95 | 0 |
| tropa-voice-mini alone | 0 | 101 | 3 |

The formula was committed before it was computed on these clips, and the weights were not tuned. This is a small check: differences of a few clips prove nothing, many clips come from the same public collections as our training data, and only 8 real clips are of a kind our model never trained on. Report: `evaluation/audio/team-and-open.json`.

**Larger checks (21 December night).** On 902 clips the vote flagged 2 of 390 real voices and caught 495 of 512 AI voices as shipped (our model alone: 24 and 467). On Aibyn's set of sources our model never saw (test split), the vote flagged 4 of 167 real voices and caught 359 of 367 AI voices, about the same as tropa-voice-mini alone (3 and 360) and better than our model alone (17 and 340). Details and one failed condition: `DECISIONS.md`, `evaluation/audio/vote-on-open-voice-set.json`.

A synthetic-voice result can only raise the text verdict (Safe → Suspicious, Suspicious → Scam when the text already shows danger signals), never lower it.

**Why an open model was added (2026-12-20).** In a live test the bot called an AI-generated clip more likely human. On 534 clips of everyday recordings and TTS systems that were not used to choose the thresholds:

| Model | EER | Real clips flagged | Synthetic clips caught | Time for 8 s |
| --- | --- | --- | --- | --- |
| tropa-voice-mini | 0.019 | 2.4% | 98.4% | 4.9 s |
| NII wav2vec-small AntiDeepfake | 0.108 | 10.8% | 88.8% | 1.4 s |
| Team model | 0.354 | 47.9% | 72.8% | 1.0 s |

By language, tropa-voice-mini flags 0% of real Russian, 0% of real Kazakh and 5.1% of real English clips, and catches 100%, 100% and 95%. Russian ElevenLabs clips are all caught, English ones 85%. Limits: about 40 clips per source; the only Kazakh synthetic voice is the older MMS; 8 of the 40 far-field recordings were loud enough to score; the authors do not disclose their training data, so some of these clips may be familiar to the model. On the dev clips it caught only 57.5% of Piper voices. Scores from 0.11 to 0.67 are reported as "not sure" (12.6% of real clips). Report: `evaluation/audio/open-voice-models.json`; rerun with `scripts/compare_open_voice_models.py`.

**Team model on its own test.** Held-out test split (900 clips; speakers, sentences and generators unseen in training; see `evaluation/audio/DATASET.md`):

| Model | Accuracy | EER | Real clips flagged | Synthetic clips caught |
| --- | --- | --- | --- | --- |
| Team model (WavLM + logistic regression) | 0.958 | 0.047 | 4.7% | 96.2% |
| Borrowed LCNN (ASVspoof 2019) | 0.810 | 0.158 | 34.9% | 96.9% |

**These figures do not carry over to everyday recordings.** The test set is mostly clean read speech. On a later check with varied recordings (`evaluation/audio/varied-speech-round2.json`, 400 real and 357 synthetic clips) our team model flags 30% of real clips and catches 43% of synthetic ones; on an earlier group it flagged 88% of far-field Russian clips and 56% of Kazakh conversation clips. Two retrained heads fixed most of this (second one: 4% flagged, 97% caught) but got worse on the test set above (EER 0.124), so the adoption rule fixed in advance rejected them and the team head stayed as it was. With `VOICE_DETECTOR=team`, treat a "synthetic" answer on a noisy or distant recording as weak evidence; the bot says so. This weakness is one reason why an open model was added (see above).

Weak spots: real Russian FLEURS clips are flagged 12.7% of the time, and the unseen Piper `ruslan` voice is caught 89%. A probe with 8 simple signal statistics (no WavLM) reaches test EER 0.20 overall and 0.067 on Russian, so part of the ru/kk separation comes from recording-chain differences between FLEURS and TTS audio, not only from voice synthesis cues. Synthetic speech here comes from open TTS systems and 2019-era attacks; modern commercial voice clones were not tested. Training on noise/phone/Opus-augmented copies (`scripts/augment_voice_model.py`) halved Russian false alarms but raised them for English and Kazakh real speech and on noisy audio, so it was not adopted (`evaluation/audio/augmentation-report.json`, DECISIONS.md). **Unseen English voices (2026-12-09).** Through the bot's own audio path, the 60 English test messages read by voices the model never saw: Windows SAPI Zira caught 100%, Piper `en_GB-cori` 80%, Piper `en_US-ljspeech` only 47% (`evaluation/audio/unseen-voices-report.json`, `english-tts-experiment.json`). Training has no English VITS voice. Adding 180 Piper English clips to training raised these to 97% / 93% but also raised false alarms on real English speech from 0.7% to 7.3% and test EER from 0.047 to 0.062, so it was not adopted. Adding 180 real LibriSpeech English clips as well did not help either (test EER 0.062; ljspeech fell to 28%, likely because both LibriSpeech and LJ Speech are audiobook recordings; `english-tts-real-experiment.json`). The current model flags 3.3% of 120 real LibriSpeech clips from unseen speakers. **Unseen Russian voices (2026-12-15).** The 120 Russian test messages read by Piper `ru_RU-irina` (never in any split) are caught 95.8%, and by Windows SAPI Irina (dev split only) 100% (`evaluation/audio/unseen-voices-ru-kk-report.json`). So open VITS/SAPI voices are caught in Russian too; the known miss is a modern online TTS voice (a rugpt.io clip sent to the bot in a manual test scored 26% synthetic). No unseen Kazakh generator was available offline, and no modern commercial Russian voices were tested, so the model was not retrained. **"Not sure" answers (2026-12-19).** Scores from 0.29 up to the threshold (0.45) are now reported as "not sure" instead of "more human-like", and a human-like answer warns that modern AI voices are often missed. The band was chosen on dev (at most 10% of real clips in it); on test, 6.9% of real and 3.6% of synthetic clips fall into it, and detection and false-alarm figures do not change (`evaluation/audio/uncertain-band-report.json`). It does not fix the gap: 31% of 680 modern MLAAD clips still score as human-like, as does the rugpt.io clip (0.27). **Modern TTS (MLAAD, 2026-12-16).** Nine modern Russian/Kazakh TTS systems held out from MLAAD (Fish-S2-Pro, MOSS-TTS, VoxCPM2, OuteTTS, Audio8, supertonic-3, Kazakh drama-3) are caught only 31% by the current model; the rugpt.io clip scores 0.27. Adding 680 clips from 17 other MLAAD systems to training raises this to 98.6% (rugpt.io 0.99) but worsens test EER 0.047 → 0.064 and real-speech false alarms 4.7% → 6.4% (English 0.7% → 7.3%, Kazakh 0.7% → 6.0%; Russian improves 12.7% → 6.0%), and Piper `ruslan` drops 89% → 68%. Not adopted under the rule fixed before the run (`evaluation/audio/mlaad-experiment.json`). Full reports: `evaluation/audio/team-model-report.json`, `lcnn-test-report.json`, `shortcut-probe-report.json`. Retrain with `python -m pip install -r requirements-train.txt`, then `python scripts/build_voice_dataset.py ...` and `python scripts/train_voice_model.py extract` / `train`.

`VOICE_DETECTOR=lcnn` switches to the borrowed baseline: on first use, the bot downloads the pinned 3 MB LCNN ONNX weights into `models/voice/` (not committed). It is a research prototype based on ASVspoof 2019 LA. Its model card marks the weights research-only and warns that newer generators, noise, and phone audio can reduce accuracy. On our test split it flags a third of real clips (table above). For either model, a human-like score does not identify the speaker or prove authenticity; treat the score as a warning signal only. [Model card](https://huggingface.co/FTIMSDeepFake/deepfake-audio-detector).

## Evaluation

Three synthetic multilingual sets, with no real names, phone numbers, audio, or personal messages:

- `data/evaluation.jsonl`: 42-message development pilot. The rules were tuned on it, so it is not a held-out score.
- `data/messages_dev.jsonl`: 150-message dev set for tuning the rules.
- `data/messages_test.jsonl`: 300-message frozen held-out test set (labeling guide: `evaluation/LABELING.md`). Rules baseline (current, v3): accuracy 0.760, macro F1 0.746, false-alarm rate 6.7%, scam warning rate 95%; the last clean held-out run (v2) was accuracy 0.677 with 2.9% false alarms, because one rule was corrected after seeing test results. Rules are tuned on `data/messages_dev.jsonl` (150 messages). Details and per-language results are in `evaluation/README.md`.

Use `--data data/messages_test.jsonl` to score the test set. Reports include false-alarm rate, scam warning rate, per-language metrics and per-message latency.

```powershell
$env:PYTHONPATH = "src"
python -m unittest discover -s tests -v
python scripts/evaluate.py --mode baseline
python scripts/evaluate.py --mode compare
```

The AI run requires `AI_API_KEY` and `AI_MODEL`. `compare` runs one AI request per example and reports accuracy, macro precision/recall/F1, per-class metrics, AI-minus-baseline deltas, and actual model IDs used. The AI run on the 300-message test set is split into daily batches because of the free quota: `python scripts/evaluate.py --mode ai --data data/messages_test.jsonl --predictions evaluation/text/ai-test-predictions.jsonl --batch 50` saves each verdict and continues where it stopped; `--batch 0` only reports. The run is complete: with the AI, accuracy is 0.830 (rules 0.760) and no scam goes without a warning (rules 95%), but 22.9% of safe messages are flagged (rules 6.7%). Details and limits are in `evaluation/README.md`, together with the later run with Claude Haiku 5.5 (accuracy 0.927, 12.4% of safe messages flagged).

### Optional audio-model evaluation

The repository does not include audio or a manifest. After assembling a locally stored, licensed/consented test set and creating `evaluation/audio/manifest.jsonl`, follow [the audio evaluation instructions](evaluation/audio/README.md) and run:

```powershell
python -m pip install -r requirements-audio.txt
python scripts/audit_audio_manifest.py --manifest evaluation/audio/manifest.jsonl
python scripts/evaluate_audio.py --manifest evaluation/audio/manifest.jsonl --split test --output evaluation/audio/test-report.json
```

The manifest audit checks that declared speaker, source-recording, and (for synthetic clips) generator groups do not cross splits. The report includes aggregate metrics only and records the pinned model revision. Do not report it as a final score unless the test split is frozen and speakers, source recordings, and synthetic generation conditions are separated from development data. The team model's frozen-test results are in `evaluation/audio/team-model-report.json`.

## Differences from the proposal

| Proposal | What the project does | Why |
| --- | --- | --- |
| A voice-clone detector trained by the team | The team's model (51%) and the open tropa-voice-mini (49%) vote | The team's model alone flagged too many real voices and missed older TTS (`DECISIONS.md`, 2026-12-20 and 2026-12-21) |
| Fine-tuned WavLM | Frozen WavLM Base Plus with a logistic-regression head | Fast on a laptop CPU, small data set |
| Common Voice and In-the-Wild for voice training | FLEURS, Golos, KSC2, MLAAD, ASVspoof and others (`evaluation/audio/DATASET.md`) | Licences, speaker separation, Kazakh speech |
| UCI SMS spam data for text | 300 test and 150 development messages written by an AI, reviewed by the team | Russian and Kazakh scam patterns; no personal data |
| A web API (FastAPI) | Telegram bot only | Time; Telegram is where the messages arrive |
| Reply in about 15 s | About 12-13 s for an 8 s voice message on an i5-8265U, before the LLM call | Measured after the speedups of 2026-12-21 |

The proposal names Aibyn for Telegram, API and LLM, Arnur for data and labeling, and Yernur for the voice model, transcription and evaluation. `REFLECTION.md` says who did what in the end.

## Project files

- `PLAN.md`: implementation plan and milestones.
- `AGENTS.md`: instructions for coding agents.
- `DECISIONS.md`: scope and design decisions.
- `agent-logs/`: notes from the real agent sessions (Codex, Claude Code, Gemini via Antigravity CLI), one file per session.
- `REFLECTION.md`: the team's reflection, with a part by each member.
- `tests/`: unit tests for the offline behavior.
- `evaluation/audio/README.md`: local audio-evaluation protocol; the dataset and manifest are team-supplied and stay out of Git.

## Privacy and limits

VoiceShield is a warning aid, not proof that a message or voice is authentic. Users should verify requests through a known, separate contact channel. Avoid uploading private or sensitive recordings to an external model unless you have permission and have checked that provider's current data terms. Uploaded voice bytes are not saved by this application.

## Dependencies and credits

The core MVP uses Python's standard library. The optional voice features need NumPy, ONNX Runtime, faster-whisper (OpenAI Whisper weights, MIT license), PyTorch and Transformers (for the WavLM Base Plus encoder), and FFmpeg. The Kazakh speech model is akuzdeuov/whisper-base.kk (Apache-2.0). The default voice check is wasitaigeneratedcom/ai-voice-detector-small (Apache-2.0). The LLM service (and optional transcription API) is an external API configured by the user; no provider is included or paid for by this repository. The evaluation examples are synthetic and written for this project.

API references: [Telegram Bot API](https://core.telegram.org/bots/api), [OpenAI-compatible chat completions](https://developers.openai.com/api/reference/resources/chat/subresources/completions/methods/create), and [audio transcription endpoint](https://developers.openai.com/api/reference/resources/audio/subresources/transcriptions/methods/create).
