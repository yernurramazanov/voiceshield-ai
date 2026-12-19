"""Minimal Telegram long-polling bot. Message content is never logged or saved."""

from __future__ import annotations

import json
import os
import re
import time
from dataclasses import replace
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen

from .ai import OpenAICompatibleClient
from .config import load_local_env
from .risk import Analysis, _language, analyze_baseline, combine_with_voice
from .transcription import Transcriber, create_transcriber


# Fixed reply text per language. The reply follows the language of the analysed message;
# /start and errors follow the user's Telegram interface language (not stored).
UI = {
    "ru": {
        "labels": {"Safe": "Безопасно", "Suspicious": "Подозрительно", "Scam": "Мошенничество"},
        "confidence": "уверенность",
        "transcript": "Расшифровка",
        "signals": "Признаки",
        "voice_model": "Модель голоса",
        "experimental": "Экспериментальная аудиомодель",
        "synthetic": "{name}: похоже на синтезированный голос (синтез {score:.0%}). Это не доказательство: живую речь с шумом или издалека модель часто принимает за синтез. Личность это не подтверждает.",
        "human": "{name}: больше похоже на живой голос (синтез {score:.0%}). Это не гарантия: современные ИИ-голоса модель часто пропускает. Личность это не подтверждает.",
        "not_sure": "{name}: не уверена, живой это голос или синтез (синтез {score:.0%}). Проверьте собеседника другим способом, например перезвоните по известному номеру.",
        "uncertain": "{name}: не удалось оценить (нет чёткой речи).",
        "unavailable": "Проверка голоса недоступна; проверено только содержание.",
        "footer": "Это оценка, а не доказательство того, кто отправил сообщение.",
        "start": "Пришлите подозрительное сообщение, голосовое, видео или кружок, и я его проверю: на признаки мошенничества и, для голоса, на признаки синтеза ИИ. Голос расшифровывается на этом сервере (или у настроенного провайдера) и ботом не сохраняется. Не присылайте чужие личные записи без разрешения.",
        "private_only": "Ради приватности пишите VoiceShield в личном чате.",
        "unsupported": "Пришлите текст, голосовое, аудио или видео (проверяется его звук).",
        "checking_text": "⏳ Проверяю сообщение…",
        "checking_voice": "⏳ Получил. Расшифровываю и проверяю голос, обычно это 10–20 секунд…",
        "ai_unavailable": "ИИ-анализ сейчас недоступен, поэтому сообщение проверено только по правилам.",
        "error": "Не удалось проверить сообщение. Попробуйте позже; вердикт не вынесен.",
    },
    "kk": {
        "labels": {"Safe": "Қауіпсіз", "Suspicious": "Күдікті", "Scam": "Алаяқтық"},
        "confidence": "сенімділік",
        "transcript": "Мәтіні",
        "signals": "Белгілер",
        "voice_model": "Дауыс моделі",
        "experimental": "Тәжірибелік аудио модель",
        "synthetic": "{name}: дауыс синтезделгенге ұқсайды (синтез {score:.0%}). Бұл дәлел емес: модель шулы немесе алыстан жазылған тірі дауысты жиі синтез деп қабылдайды. Бұл жіберушінің кім екенін растамайды.",
        "human": "{name}: тірі дауысқа көбірек ұқсайды (синтез {score:.0%}). Бұл кепілдік емес: модель заманауи ЖИ дауыстарын жиі байқамайды. Бұл жіберушінің кім екенін растамайды.",
        "not_sure": "{name}: тірі дауыс па, әлде синтез бе, сенімді емес (синтез {score:.0%}). Адамды басқа жолмен тексеріңіз, мысалы, өзіңізге белгілі нөмірге қоңырау шалыңыз.",
        "uncertain": "{name}: бағалау мүмкін болмады (анық сөз жоқ).",
        "unavailable": "Дауысты тексеру қолжетімсіз; тек мазмұны тексерілді.",
        "footer": "Бұл тек бағалау, хабарламаны кім жібергенінің дәлелі емес.",
        "start": "Күдікті хабарламаны, дауыстық хабарды, бейнені немесе дөңгелек бейнені жіберіңіз, мен тексеремін: алаяқтық белгілеріне және дауыс үшін жасанды интеллект синтезінің белгілеріне. Дауыс осы серверде (немесе бапталған провайдерде) мәтінге айналады, бот оны сақтамайды. Басқа адамның жеке жазбаларын рұқсатсыз жібермеңіз.",
        "private_only": "Құпиялылық үшін VoiceShield-ке жеке чатта жазыңыз.",
        "unsupported": "Мәтін, дауыстық хабар, аудио немесе бейне жіберіңіз (оның дыбысы тексеріледі).",
        "checking_text": "⏳ Хабарламаны тексеріп жатырмын…",
        "checking_voice": "⏳ Қабылдадым. Дауысты мәтінге айналдырып, тексеріп жатырмын, әдетте 10–20 секунд…",
        "ai_unavailable": "ЖИ-талдау қазір қолжетімсіз, сондықтан хабарлама тек ережелер бойынша тексерілді.",
        "error": "Хабарламаны тексеру мүмкін болмады. Кейінірек қайталап көріңіз; қорытынды шығарылған жоқ.",
    },
    "en": {
        "labels": {"Safe": "Safe", "Suspicious": "Suspicious", "Scam": "Scam"},
        "confidence": "confidence",
        "transcript": "Transcript",
        "signals": "Signals",
        "voice_model": "Voice model",
        "experimental": "Experimental audio model",
        "synthetic": "{name}: synthetic-like signal (score {score:.0%}). This is not proof: the model often mistakes noisy or distant recordings of real people for synthetic speech. This does not verify identity.",
        "human": "{name}: more human-like signal (score {score:.0%} synthetic). This is no guarantee: the model often misses modern AI voices. This does not verify identity.",
        "not_sure": "{name}: not sure whether this voice is human or synthetic (score {score:.0%} synthetic). Check the person another way, for example call back on a number you already know.",
        "uncertain": "{name}: uncertain (no clear speech signal).",
        "unavailable": "Voice check: unavailable; transcript content was checked only.",
        "footer": "This is an estimate, not proof of who sent the message.",
        "start": "Send a suspicious text, voice message, video or video note and I will check it for scam signs and, for voice, for signs of AI-generated speech. Voice is transcribed on this server (or by the configured provider) and is not saved by this bot. Do not send private recordings without permission.",
        "private_only": "For privacy, send messages to VoiceShield in a private chat.",
        "unsupported": "Please send text, a voice message, audio or a video (its sound is checked).",
        "checking_text": "⏳ Checking the message…",
        "checking_voice": "⏳ Got it. Transcribing and checking the voice, usually 10–20 seconds…",
        "ai_unavailable": "AI analysis is unavailable right now, so the message was checked with the rules only.",
        "error": "I could not analyze that message. Please try again later; no verdict was produced.",
    },
}


def interface_language(message: object) -> str:
    """ru/kk/en from the sender's Telegram app language; Russian otherwise."""
    sender = message.get("from") if isinstance(message, dict) else None
    code = str(sender.get("language_code") or "") if isinstance(sender, dict) else ""
    code = code.split("-")[0].casefold()
    return code if code in UI else "ru"


def polling_backoff(failures: int) -> float:
    """Seconds to wait after the n-th consecutive polling failure: 3, 6, 12, 24, 48, then 60."""
    return float(min(60, 3 * 2 ** max(0, failures - 1)))


def format_result(result: Analysis, transcript: str | None = None, voice_signal: dict[str, object] | None = None, language: str = "en") -> str:
    ui = UI.get(language, UI["en"])
    lines = [f"VoiceShield: {ui['labels'][result.label]} ({result.confidence:.0%} {ui['confidence']})"]
    if transcript:
        # Keep the reply useful without echoing an arbitrarily long received message.
        safe_transcript = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f]", "", transcript)[:700]
        lines.extend(("", f"{ui['transcript']}: {safe_transcript}"))
    if result.reasons:
        lines.extend(("", f"{ui['signals']}:", *[f"• {reason}" for reason in result.reasons]))
    if result.source.startswith("rules-fallback"):
        lines.extend(("", ui["ai_unavailable"]))
    if voice_signal is not None:
        label = voice_signal.get("label")
        score = voice_signal.get("score")
        name = ui["voice_model"] if voice_signal.get("model") == "team-wavlm-logreg" else ui["experimental"]
        if label == "possible_synthetic" and isinstance(score, (float, int)):
            lines.extend(("", ui["synthetic"].format(name=name, score=score)))
        elif label == "more_likely_bona_fide" and isinstance(score, (float, int)):
            lines.extend(("", ui["human"].format(name=name, score=score)))
        elif label == "not_sure" and isinstance(score, (float, int)):
            lines.extend(("", ui["not_sure"].format(name=name, score=score)))
        elif label == "uncertain":
            lines.extend(("", ui["uncertain"].format(name=name)))
        else:
            lines.extend(("", ui["unavailable"]))
    lines.extend(("", result.next_step, "", ui["footer"]))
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
        # On by default since the team model is the default detector; VOICE_DETECTOR_ENABLED=0 turns it off.
        self.voice_detection_enabled = voice_detector is not None or os.getenv("VOICE_DETECTOR_ENABLED", "1").strip().casefold() not in {"0", "false", "no"}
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

    def _progress(self, chat_id: object, text: str) -> int | None:
        """Send a short "checking..." note so a slow analysis does not look like a dead bot."""
        try:
            sent = self._telegram("sendMessage", {"chat_id": chat_id, "text": text}, timeout=10.0)
        except Exception:
            return None
        message_id = sent.get("message_id") if isinstance(sent, dict) else None
        return message_id if isinstance(message_id, int) else None

    def _deliver(self, chat_id: object, text: str, progress_id: int | None) -> None:
        """Replace the progress note with the result; send a new message if editing fails."""
        if progress_id is not None:
            try:
                self._telegram("editMessageText", {"chat_id": chat_id, "message_id": progress_id, "text": text[:3900]}, timeout=20.0)
                return
            except Exception:
                pass
        self._reply(chat_id, text)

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
            self._reply(chat_id, UI[interface_language(message)]["private_only"])
            return
        text = message.get("text")
        if isinstance(text, str) and text.strip().startswith("/start"):
            self._reply(chat_id, UI[interface_language(message)]["start"])
            return
        if isinstance(text, str) and text.strip():
            language = _language(text)
            progress = self._progress(chat_id, UI[language]["checking_text"])
            self._finish(chat_id, progress, language, lambda: format_result(self._analyze_text(text.strip()[:6000]), language=language))
            return
        # Videos and round video notes are checked through their sound track, like voice.
        voice = message.get("voice") or message.get("audio") or message.get("video_note") or message.get("video")
        if isinstance(voice, dict) and isinstance(voice.get("file_id"), str):
            language = interface_language(message)
            progress = self._progress(chat_id, UI[language]["checking_voice"])
            self._finish(chat_id, progress, language, lambda: self._analyze_voice(str(voice["file_id"])))
            return
        self._reply(chat_id, UI[interface_language(message)]["unsupported"])

    def _finish(self, chat_id: object, progress: int | None, language: str, analyze) -> None:
        try:
            reply = analyze()
        except Exception as exc:
            if progress is None:
                raise  # the polling loop sends the error reply
            print(f"Could not process one update ({type(exc).__name__}).")
            reply = UI[language]["error"]
        self._deliver(chat_id, reply, progress)

    def _analyze_text(self, text: str) -> Analysis:
        """AI verdict; if the AI provider fails (quota, network, malformed answer), use the rules and say so."""
        try:
            return self.ai.analyze(text)
        except Exception as exc:
            print(f"AI analysis unavailable ({type(exc).__name__}); using the rules.")
            return replace(analyze_baseline(text), source="rules-fallback")

    def _analyze_voice(self, file_id: str) -> str:
        audio = self._download_voice(file_id)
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
        result = combine_with_voice(self._analyze_text(transcript[:6000]), voice_signal, transcript)
        return format_result(result, transcript, voice_signal, language=_language(transcript))

    def run(self) -> None:
        offset: int | None = None
        failures = 0
        print("VoiceShield bot is running. Submitted content is not logged.")
        while True:
            params: dict[str, object] = {"timeout": 25, "allowed_updates": json.dumps(["message"])}
            if offset is not None:
                params["offset"] = offset
            try:
                updates = self._telegram("getUpdates", params, timeout=35.0)
                if failures:
                    print("Telegram connection restored.")
                failures = 0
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
                                self._reply(chat["id"], UI[interface_language(message)]["error"])
                            except Exception:
                                pass
            except KeyboardInterrupt:
                print("VoiceShield bot stopped.")
                return
            except Exception as exc:
                # Network drops and sleep/wake are normal; wait longer after each failure (max 60 s) and keep going.
                failures += 1
                delay = polling_backoff(failures)
                print(f"Telegram polling failed ({type(exc).__name__}); retry {failures} in {delay:.0f} s.")
                time.sleep(delay)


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
