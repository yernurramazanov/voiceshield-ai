"""Minimal Telegram long-polling bot. Message content is never logged or saved."""

from __future__ import annotations

import json
import os
import re
import time
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen

from .ai import OpenAICompatibleClient
from .config import load_local_env
from .risk import Analysis, combine_with_voice
from .transcription import Transcriber, create_transcriber


def format_result(result: Analysis, transcript: str | None = None, voice_signal: dict[str, object] | None = None) -> str:
    lines = [f"VoiceShield: {result.label} ({result.confidence:.0%} confidence)"]
    if transcript:
        # Keep the reply useful without echoing an arbitrarily long received message.
        safe_transcript = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f]", "", transcript)[:700]
        lines.extend(("", f"Transcript: {safe_transcript}"))
    if result.reasons:
        lines.extend(("", "Signals:", *[f"• {reason}" for reason in result.reasons]))
    if voice_signal is not None:
        label = voice_signal.get("label")
        score = voice_signal.get("score")
        name = "Voice model" if voice_signal.get("model") == "team-wavlm-logreg" else "Experimental audio model"
        if label == "possible_synthetic" and isinstance(score, (float, int)):
            lines.extend(("", f"{name}: synthetic-like signal (score {score:.0%}). This does not verify identity."))
        elif label == "more_likely_bona_fide" and isinstance(score, (float, int)):
            lines.extend(("", f"{name}: more human-like signal (score {score:.0%} synthetic). This does not verify identity."))
        elif label == "uncertain":
            lines.extend(("", f"{name}: uncertain (no clear speech signal)."))
        else:
            lines.extend(("", "Voice check: unavailable; transcript content was checked only."))
    lines.extend(("", result.next_step, "", "This is an estimate, not proof of who sent the message."))
    return "\n".join(lines)


def create_voice_detector():
    """VOICE_DETECTOR=team (default, our trained model) or lcnn (third-party research baseline)."""
    choice = os.getenv("VOICE_DETECTOR", "team").strip().casefold() or "team"
    if choice == "team":
        from .voice_model import TeamVoiceDetector
        return TeamVoiceDetector()
    if choice == "lcnn":
        from .voice_detector import VoiceAuthenticityDetector
        return VoiceAuthenticityDetector()
    raise RuntimeError("VOICE_DETECTOR must be 'team' or 'lcnn'")


class TelegramBot:
    def __init__(self, token: str, ai: OpenAICompatibleClient | None = None, max_audio_bytes: int = 20_000_000, voice_detector=None, transcriber: Transcriber | None = None):
        if not token:
            raise RuntimeError("TELEGRAM_BOT_TOKEN is not set")
        self.token = token
        self.ai = ai or OpenAICompatibleClient()
        self._transcriber = transcriber
        self.max_audio_bytes = max_audio_bytes
        self.voice_detector = voice_detector
        self.voice_detection_enabled = voice_detector is not None or os.getenv("VOICE_DETECTOR_ENABLED", "").casefold() in {"1", "true", "yes"}
        self.api = f"https://api.telegram.org/bot{token}"

    @property
    def transcriber(self) -> Transcriber:
        if self._transcriber is None:
            self._transcriber = create_transcriber(self.ai)
        return self._transcriber

    def _telegram(self, method: str, params: dict[str, object] | None = None, timeout: float = 40.0) -> object:
        body = urlencode(params or {}).encode("utf-8")
        request = Request(f"{self.api}/{method}", data=body, headers={"Content-Type": "application/x-www-form-urlencoded"})
        try:
            with urlopen(request, timeout=timeout) as response:
                result = json.loads(response.read().decode("utf-8"))
        except (HTTPError, URLError, TimeoutError, json.JSONDecodeError) as exc:
            raise RuntimeError(f"Telegram {method} request failed ({type(exc).__name__})") from None
        if not result.get("ok"):
            raise RuntimeError(f"Telegram {method} returned an error")
        return result.get("result")

    def _download_voice(self, file_id: str) -> bytes:
        meta = self._telegram("getFile", {"file_id": file_id}, timeout=20.0)
        file_path = meta.get("file_path") if isinstance(meta, dict) else None
        file_size = meta.get("file_size", 0) if isinstance(meta, dict) else 0
        if not file_path or not isinstance(file_path, str):
            raise RuntimeError("Telegram did not return a voice file path")
        if file_size and int(file_size) > self.max_audio_bytes:
            raise RuntimeError("Voice message exceeds the configured size limit")
        request = Request(f"https://api.telegram.org/file/bot{self.token}/{file_path}")
        try:
            with urlopen(request, timeout=40.0) as response:
                data = response.read(self.max_audio_bytes + 1)
        except (HTTPError, URLError, TimeoutError) as exc:
            raise RuntimeError(f"Telegram file download failed ({type(exc).__name__})") from None
        if len(data) > self.max_audio_bytes:
            raise RuntimeError("Voice message exceeds the configured size limit")
        return data

    def _reply(self, chat_id: object, text: str) -> None:
        self._telegram("sendMessage", {"chat_id": chat_id, "text": text[:3900]}, timeout=20.0)

    def _handle(self, update: dict[str, object]) -> None:
        message = update.get("message")
        if not isinstance(message, dict):
            return
        chat = message.get("chat", {})
        chat_id = chat.get("id") if isinstance(chat, dict) else None
        if chat_id is None:
            return
        chat_type = chat.get("type") if isinstance(chat, dict) else None
        if chat_type != "private":
            self._reply(chat_id, "For privacy, send messages to VoiceShield in a private chat.")
            return
        text = message.get("text")
        if isinstance(text, str) and text.strip().startswith("/start"):
            self._reply(chat_id, "Send a suspicious text or voice message and I will check it. Voice is transcribed on this server (or by the configured provider) and is not saved by this bot. Do not send private recordings without permission.")
            return
        if isinstance(text, str) and text.strip():
            result = self.ai.analyze(text.strip()[:6000])
            self._reply(chat_id, format_result(result))
            return
        voice = message.get("voice") or message.get("audio")
        if isinstance(voice, dict) and isinstance(voice.get("file_id"), str):
            audio = self._download_voice(str(voice["file_id"]))
            voice_signal = None
            if self.voice_detection_enabled:
                try:
                    if self.voice_detector is None:
                        self.voice_detector = create_voice_detector()
                    voice_signal = self.voice_detector.analyze_telegram_audio(audio)
                except Exception:
                    voice_signal = {"label": "unavailable", "score": None}
            try:
                transcript = self.transcriber.transcribe(audio, "voice.ogg", "audio/ogg")
            finally:
                del audio  # release the voice bytes before the slower LLM call
            result = combine_with_voice(self.ai.analyze(transcript[:6000]), voice_signal, transcript)
            self._reply(chat_id, format_result(result, transcript, voice_signal))
            return
        self._reply(chat_id, "Please send plain text or a Telegram voice/audio message.")

    def run(self) -> None:
        offset: int | None = None
        print("VoiceShield bot is running. Submitted content is not logged.")
        while True:
            params: dict[str, object] = {"timeout": 25, "allowed_updates": json.dumps(["message"])}
            if offset is not None:
                params["offset"] = offset
            try:
                updates = self._telegram("getUpdates", params, timeout=35.0)
                for update in updates if isinstance(updates, list) else []:
                    if not isinstance(update, dict):
                        continue
                    offset = int(update.get("update_id", 0)) + 1
                    try:
                        self._handle(update)
                    except Exception as exc:  # keep polling; never print the message or token
                        print(f"Could not process one update ({type(exc).__name__}).")
                        message = update.get("message", {})
                        chat = message.get("chat", {}) if isinstance(message, dict) else {}
                        if isinstance(chat, dict) and chat.get("id") is not None:
                            try:
                                self._reply(chat["id"], "I could not analyze that message. Please try again later; no verdict was produced.")
                            except Exception:
                                pass
            except KeyboardInterrupt:
                print("VoiceShield bot stopped.")
                return
            except Exception as exc:
                print(f"Telegram polling failed ({type(exc).__name__}); retrying shortly.")
                time.sleep(3)


def run_from_environment() -> None:
    load_local_env()
    token = os.getenv("TELEGRAM_BOT_TOKEN", "")
    if not os.getenv("AI_API_KEY") or not os.getenv("AI_MODEL"):
        raise RuntimeError("Set AI_API_KEY and AI_MODEL in .env before starting the bot")
    max_audio = int(os.getenv("MAX_AUDIO_BYTES", "20000000"))
    bot = TelegramBot(token, max_audio_bytes=max_audio)
    transcriber = bot.transcriber
    if hasattr(transcriber, "_load"):
        print("Loading the local Whisper model (first run downloads it)...")
        transcriber._load()
    bot.run()
