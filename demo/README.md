# Demo video kit

The team's finished video: [voiceshield-demo.mp4](https://github.com/yernurramazanov/voiceshield-ai/releases/download/v1.0/voiceshield-demo.mp4). It uses the team's own messages instead of the script below.

Everything needed to record a 2–3 minute screen video of the bot. All messages are taken from the synthetic test set (`data/messages_test.jsonl`, no personal data); all AI voices are open TTS voices, not imitations of real people.

## Prepare

1. Start the bot: `python -m voiceshield bot` (with `PYTHONPATH=src` and ffmpeg on `PATH`). Wait for `VoiceShield bot is running`.
2. Generate the AI voice notes: `python scripts/make_demo_audio.py`. They appear in `demo/audio/` (not committed).
3. Send yourself the `.ogg` files (e.g. via Telegram Desktop "Saved Messages") so you can forward them to the bot during recording.
4. For the "real voice" part, record your own voice note reading one of the messages below. Do not use anyone else's voice.

## Script (about 2.5 minutes)

| Time | Show | Say (one sentence) |
| --- | --- | --- |
| 0:00 | `/start` in the bot | What VoiceShield does: checks text, voice and video for scam signs and AI-generated voice, in Russian, Kazakh and English. |
| 0:15 | Send `demo-ru-safe-035` text | A normal message is Safe: no false alarm. |
| 0:30 | Send `demo-ru-suspicious-017` text | A link from an unknown sender is Suspicious: check before opening. |
| 0:45 | Send `demo-ru-scam-017` text | Card verification request is Scam; the bot names the signals. |
| 1:00 | Send `demo-kk-scam-044` text, then `demo-en-scam-001` text | The same works in Kazakh and English. |
| 1:20 | Forward `demo-ru-scam-043.ogg` (AI voice) | First the "⏳ checking" note, then the transcript, the Scam verdict and the voice model: synthetic voice. |
| 1:45 | Send your own voice note | No signs of an AI voice should be found in your own voice. |
| 2:05 | Forward `demo-ru-safe-017.ogg` (AI voice, harmless text) | The text is harmless, but the voice is synthetic, so the bot raises it to Suspicious: the voice check works even when the words look normal. |
| 2:20 | Close on the footer line | The bot gives an estimate, not proof; it stores no messages. |

## Messages

`demo/messages.json` lists the texts with their expected labels. `voice: true` marks the ones rendered as voice notes.

## Be honest in the video

- Two models vote on the voice: the team's own (51%) and an open one that the team did not train (49%). Say so.
- With `VOICE_DETECTOR=team`: the Russian and Kazakh AI voices in this kit (`ru_RU-denis`, `kk_KZ-issai`) are in the team model's training data, so they are easier to catch than an unknown voice. The English voice (`en_US-libritts_r`) is not, and the model misses it (see the dry run below). Say this if you show it. `README.md` reports detection on voices the model never saw.
- The text verdicts depend on the free AI route of the day; if the AI is unavailable the bot says so and uses the rules.

## Dry run (2026-12-15, team voice model, rules verdict, no AI)

**These voice scores are from the team model, not from today's default, and the dry run was not repeated.** The default model caught only 57.5% of Piper clips on the dev set, and these demo files are Piper voices. Send them to the bot before recording; if one is missed, show the miss or use another AI clip that does not imitate a real person.

| File | Voice model | Verdict |
| --- | --- | --- |
| `demo-ru-scam-043.ogg` | synthetic (0.92) | Scam |
| `demo-kk-scam-044.ogg` | synthetic (0.90) | Scam |
| `demo-ru-safe-017.ogg` | synthetic (0.84) | Suspicious (raised by the voice) |
| `demo-en-scam-001.ogg` | **not sure (0.40)** | Scam (from the words) |

The English clip is a miss by the team voice model: `en_US-libritts_r` is not in its training data. It is a fair example of the limitation, so it can be shown as such, or left out. With the AI on, text verdicts may differ; the rules alone call `demo-kk-suspicious-008` Safe.

