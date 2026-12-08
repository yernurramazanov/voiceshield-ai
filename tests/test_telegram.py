import contextlib
import io
import os
import sys
from pathlib import Path
import tempfile
import unittest
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from voiceshield.risk import Analysis  # noqa: E402
from voiceshield.telegram_bot import TelegramBot, format_result  # noqa: E402


class FakeAI:
    def __init__(self):
        self.calls = []

    def analyze(self, text):
        self.calls.append(text)
        return Analysis("Suspicious", 0.7, ("Example signal",), "Verify independently.")

    def transcribe(self, audio, filename, content_type):
        self.transcription = (audio, filename, content_type)
        return "Transcript text"


class FakeVoiceDetector:
    def __init__(self):
        self.audio = None

    def analyze_telegram_audio(self, audio):
        self.audio = audio
        return {"label": "possible_synthetic", "score": 0.91, "windows": 1}


class BrokenVoiceDetector:
    def analyze_telegram_audio(self, audio):
        raise RuntimeError("optional model unavailable")


class TelegramPrivacyTests(unittest.TestCase):
    def bot(self):
        ai = FakeAI()
        bot = TelegramBot("test-token", ai=ai, transcriber=ai)
        bot.voice_detection_enabled = False  # keep these tests off the real WavLM model
        bot.replies = []
        bot._reply = lambda chat_id, text: bot.replies.append((chat_id, text))
        return bot

    def test_group_message_is_not_analyzed(self):
        bot = self.bot()
        bot._handle({"message": {"chat": {"id": -1, "type": "group"}, "from": {"language_code": "en"}, "text": "send money now"}})
        self.assertEqual(bot.ai.calls, [])
        self.assertIn("private chat", bot.replies[0][1])

    def test_private_text_is_analyzed_and_replied_to(self):
        bot = self.bot()
        bot._handle({"message": {"chat": {"id": 7, "type": "private"}, "text": "hello"}})
        self.assertEqual(bot.ai.calls, ["hello"])
        self.assertEqual(bot.replies[0][0], 7)
        self.assertIn("Suspicious", bot.replies[0][1])

    def test_voice_detector_runs_before_transcription_and_explains_limit(self):
        detector = FakeVoiceDetector()
        ai = FakeAI()
        bot = TelegramBot("test-token", ai=ai, voice_detector=detector, transcriber=ai)
        bot.replies = []
        bot._reply = lambda chat_id, text: bot.replies.append((chat_id, text))
        bot._download_voice = lambda file_id: b"in-memory-audio"
        bot._handle({"message": {"chat": {"id": 7, "type": "private"}, "voice": {"file_id": "voice-id"}}})
        reply = bot.replies[0][1]
        self.assertEqual(detector.audio, b"in-memory-audio")
        self.assertEqual(bot.ai.transcription, (b"in-memory-audio", "voice.ogg", "audio/ogg"))
        self.assertIn("synthetic-like signal", reply)
        self.assertTrue(reply.startswith("VoiceShield: Scam"))  # synthetic voice + Suspicious content
        self.assertIn("does not verify identity", reply)

    def test_voice_detector_failure_does_not_block_transcript_analysis(self):
        ai = FakeAI()
        bot = TelegramBot("test-token", ai=ai, voice_detector=BrokenVoiceDetector(), transcriber=ai)
        bot.replies = []
        bot._reply = lambda chat_id, text: bot.replies.append((chat_id, text))
        bot._download_voice = lambda file_id: b"in-memory-audio"
        bot._handle({"message": {"chat": {"id": 7, "type": "private"}, "voice": {"file_id": "voice-id"}}})
        self.assertEqual(bot.ai.calls, ["Transcript text"])
        self.assertIn("unavailable; transcript content was checked only", bot.replies[0][1])


    def test_handling_messages_writes_no_files_and_logs_no_content(self):
        bot = self.bot()
        bot._download_voice = lambda file_id: b"in-memory-audio"
        output = io.StringIO()
        previous = os.getcwd()
        with tempfile.TemporaryDirectory() as workdir:
            os.chdir(workdir)
            try:
                with contextlib.redirect_stdout(output), contextlib.redirect_stderr(output):
                    bot._handle({"message": {"chat": {"id": 7, "type": "private"}, "text": "secret code 1234"}})
                    bot._handle({"message": {"chat": {"id": 7, "type": "private"}, "voice": {"file_id": "voice-id"}}})
            finally:
                os.chdir(previous)
            self.assertEqual(os.listdir(workdir), [])
        self.assertEqual(output.getvalue(), "")
        self.assertEqual(len(bot.replies), 2)

    def test_reply_follows_message_language(self):
        result = Analysis("Scam", 0.9, ("сигнал",), "кеңес")
        kk = format_result(result, "Шешең ауырып қалды", {"label": "possible_synthetic", "score": 0.9, "model": "team-wavlm-logreg"}, language="kk")
        self.assertTrue(kk.startswith("VoiceShield: Алаяқтық (90% сенімділік)"))
        self.assertIn("Дауыс моделі", kk)
        ru = format_result(Analysis("Safe", 0.6, (), "совет"), language="ru")
        self.assertTrue(ru.startswith("VoiceShield: Безопасно"))
        self.assertIn("не доказательство", ru)

    def test_start_uses_telegram_interface_language(self):
        bot = self.bot()
        bot._handle({"message": {"chat": {"id": 7, "type": "private"}, "from": {"language_code": "kk"}, "text": "/start"}})
        bot._handle({"message": {"chat": {"id": 7, "type": "private"}, "from": {"language_code": "de"}, "text": "/start"}})
        self.assertIn("Күдікті хабарламаны", bot.replies[0][1])
        self.assertIn("Пришлите подозрительное", bot.replies[1][1])

    def test_russian_text_gets_russian_frame(self):
        bot = self.bot()
        bot._handle({"message": {"chat": {"id": 7, "type": "private"}, "text": "Привет, как дела?"}})
        self.assertIn("Подозрительно", bot.replies[0][1])  # FakeAI always says Suspicious
        self.assertNotIn("Signals", bot.replies[0][1])

    def test_video_note_sound_is_checked_like_voice(self):
        detector = FakeVoiceDetector()
        ai = FakeAI()
        bot = TelegramBot("test-token", ai=ai, voice_detector=detector, transcriber=ai)
        bot.replies = []
        bot._reply = lambda chat_id, text: bot.replies.append((chat_id, text))
        bot._download_voice = lambda file_id: b"in-memory-video"
        bot._handle({"message": {"chat": {"id": 7, "type": "private"}, "video_note": {"file_id": "round-id"}}})
        self.assertEqual(detector.audio, b"in-memory-video")
        self.assertEqual(ai.calls, ["Transcript text"])

    def test_voice_check_is_on_by_default_and_can_be_turned_off(self):
        ai = FakeAI()
        with mock.patch.dict(os.environ, {"VOICE_DETECTOR_ENABLED": ""}):
            self.assertTrue(TelegramBot("test-token", ai=ai, transcriber=ai).voice_detection_enabled)
        with mock.patch.dict(os.environ, {"VOICE_DETECTOR_ENABLED": "0"}):
            self.assertFalse(TelegramBot("test-token", ai=ai, transcriber=ai).voice_detection_enabled)


if __name__ == "__main__":
    unittest.main()
