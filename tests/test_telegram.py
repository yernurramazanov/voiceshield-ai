import contextlib
import io
import os
import sys
from pathlib import Path
import tempfile
import threading
import unittest
from unittest import mock
from urllib.error import HTTPError

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from voiceshield.risk import Analysis, analyze_baseline  # noqa: E402
from voiceshield.telegram_bot import MAX_PENDING_PER_CHAT, UI, TelegramBot, TelegramError, format_result, message_text, polling_backoff, run_from_environment  # noqa: E402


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
    def setUp(self):
        # No test reaches the real Telegram API; the progress note silently falls back to a plain reply.
        patcher = mock.patch.object(TelegramBot, "_telegram", return_value=None)
        patcher.start()
        self.addCleanup(patcher.stop)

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

    def test_unclear_and_human_like_voices_do_not_reassure(self):
        result = Analysis("Safe", 0.6, (), "advice")
        for language, unsure, caveat in (("ru", "не уверена", "не гарантия"), ("kk", "сенімді емес", "кепілдік емес"), ("en", "not sure", "no guarantee")):
            middle = format_result(result, "hi", {"label": "not_sure", "score": 0.35, "model": "team-wavlm-logreg"}, language=language)
            self.assertIn(unsure, middle)
            self.assertIn("35%", middle)
            human = format_result(result, "hi", {"label": "more_likely_bona_fide", "score": 0.1, "model": "team-wavlm-logreg"}, language=language)
            self.assertIn(caveat, human)

    def test_synthetic_answer_warns_about_false_alarms(self):
        result = Analysis("Suspicious", 0.6, (), "advice")
        for language, caveat in (("ru", "Это не доказательство"), ("kk", "Бұл дәлел емес"), ("en", "This is not proof")):
            reply = format_result(result, "hi", {"label": "possible_synthetic", "score": 0.6, "model": "team-wavlm-logreg"}, language=language)
            self.assertIn(caveat, reply)

    def test_noise_caveat_is_shown_only_for_the_team_model(self):
        result = Analysis("Suspicious", 0.6, (), "advice")
        for language, proof, noise in (("ru", "Это не доказательство", "с шумом"), ("kk", "Бұл дәлел емес", "шулы"), ("en", "This is not proof", "noisy")):
            for model, shown in (("team-wavlm-logreg", True), ("tropa-voice-mini", False)):
                reply = format_result(result, "hi", {"label": "possible_synthetic", "score": 0.9, "model": model}, language=language)
                self.assertIn(proof, reply)
                self.assertEqual(noise in reply, shown)

    def test_second_opinion_is_shown_but_never_changes_the_verdict(self):
        class Fixed:
            def __init__(self, label, score, model):
                self.signal = {"label": label, "score": score, "windows": 1, "model": model}

            def analyze_telegram_audio(self, audio):
                return dict(self.signal)

        class Calm(FakeAI):
            def analyze(self, text):
                return Analysis("Safe", 0.7, (), "Advice.")

            def transcribe(self, audio, filename, content_type):
                return "See you at dinner"

        def reply(main, second):
            ai = Calm()
            bot = TelegramBot("test-token", ai=ai, voice_detector=main, transcriber=ai)
            bot.second_opinion = second
            bot._download_voice = lambda file_id: b"audio"
            return bot._analyze_voice("file")

        human, team = Fixed("more_likely_bona_fide", 0.05, "tropa-voice-mini"), "team-wavlm-logreg"
        plain = reply(human, None)
        self.assertNotIn("Second opinion", plain)
        disagree = reply(human, Fixed("possible_synthetic", 0.9, team))
        self.assertTrue(disagree.startswith("VoiceShield: Safe"))
        self.assertIn("Second opinion, the team's model: synthetic-like (score 90%)", disagree)
        self.assertIn("The models disagree", disagree)
        self.assertNotIn("The models disagree", reply(human, Fixed("not_sure", 0.4, team)))
        self.assertEqual(reply(human, BrokenVoiceDetector()), plain)  # a fault in it changes nothing
        self.assertEqual(reply(human, Fixed("uncertain", None, team)), plain)
        raised = reply(Fixed("possible_synthetic", 0.9, "tropa-voice-mini"), Fixed("more_likely_bona_fide", 0.1, team))
        self.assertTrue(raised.startswith("VoiceShield: Suspicious"))

    def test_second_opinion_exists_in_every_language(self):
        signal = {"label": "possible_synthetic", "score": 0.9, "model": "tropa-voice-mini", "second_opinion": {"label": "more_likely_bona_fide", "score": 0.12}}
        for language, name in (("ru", "Второе мнение"), ("kk", "Екінші пікір"), ("en", "Second opinion")):
            reply = format_result(Analysis("Safe", 0.6, (), "advice"), "hi", signal, language=language)
            self.assertIn(name, reply)
            self.assertIn("12%", reply)

    def test_second_opinion_only_accompanies_the_open_model(self):
        from voiceshield.config import second_opinion_enabled
        for env, expected in (({}, True), ({"VOICE_SECOND_OPINION": "0"}, False), ({"VOICE_DETECTOR": "team"}, False), ({"VOICE_DETECTOR": "lcnn"}, False)):
            with mock.patch.dict(os.environ, env, clear=True):
                self.assertEqual(second_opinion_enabled(), expected)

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



class ProgressMessageTests(unittest.TestCase):
    def bot(self, ai=None):
        ai = ai or FakeAI()
        bot = TelegramBot("test-token", ai=ai, transcriber=ai)
        bot.voice_detection_enabled = False
        bot.calls = []

        def fake_telegram(method, params=None, timeout=40.0):
            bot.calls.append((method, dict(params or {})))
            return {"message_id": 55} if method == "sendMessage" else True

        bot._telegram = fake_telegram
        return bot

    def test_text_gets_checking_note_then_result_replaces_it(self):
        bot = self.bot()
        bot._handle({"message": {"chat": {"id": 7, "type": "private"}, "text": "Привет, как дела?"}})
        (first, sent), (second, edited) = bot.calls
        self.assertEqual(first, "sendMessage")
        self.assertIn("Проверяю", sent["text"])
        self.assertEqual(second, "editMessageText")
        self.assertEqual(edited["message_id"], 55)
        self.assertTrue(edited["text"].startswith("VoiceShield:"))

    def test_voice_note_uses_interface_language_and_is_replaced(self):
        bot = self.bot()
        bot._download_voice = lambda file_id: b"audio"
        bot._handle({"message": {"chat": {"id": 7, "type": "private"}, "from": {"language_code": "kk"}, "voice": {"file_id": "v"}}})
        self.assertIn("Қабылдадым", bot.calls[0][1]["text"])
        self.assertEqual(bot.calls[-1][0], "editMessageText")
        self.assertIn("Transcript text", bot.calls[-1][1]["text"])

    def test_failure_turns_checking_note_into_error(self):
        bot = self.bot()

        def broken_download(file_id):
            raise RuntimeError("download failed")

        bot._download_voice = broken_download
        with contextlib.redirect_stdout(io.StringIO()):
            bot._handle({"message": {"chat": {"id": 7, "type": "private"}, "from": {"language_code": "en"}, "voice": {"file_id": "v"}}})
        self.assertEqual(bot.calls[-1][0], "editMessageText")
        self.assertIn("could not analyze", bot.calls[-1][1]["text"])

    def test_ai_failure_falls_back_to_rules_and_says_so(self):
        class BrokenAI(FakeAI):
            def analyze(self, text):
                raise RuntimeError("AI provider returned HTTP 429")

        bot = self.bot(BrokenAI())
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            bot._handle({"message": {"chat": {"id": 7, "type": "private"}, "text": "Срочно сообщите код из SMS, иначе карта будет заблокирована"}})
        reply = bot.calls[-1][1]["text"]
        self.assertTrue(reply.startswith("VoiceShield: Мошенничество") or reply.startswith("VoiceShield: Подозрительно"))
        self.assertIn("только по правилам", reply)
        self.assertNotIn("Срочно", output.getvalue())  # the log line never carries message text

    def test_ai_failure_on_voice_still_reports_rules_fallback(self):
        class BrokenAI(FakeAI):
            def analyze(self, text):
                raise RuntimeError("Could not parse model result")

        bot = self.bot(BrokenAI())
        bot._download_voice = lambda file_id: b"audio"
        with contextlib.redirect_stdout(io.StringIO()):
            bot._handle({"message": {"chat": {"id": 7, "type": "private"}, "voice": {"file_id": "v"}}})
        self.assertIn("rules only", bot.calls[-1][1]["text"])

    def test_failed_edit_falls_back_to_new_message(self):
        bot = self.bot()

        def flaky(method, params=None, timeout=40.0):
            bot.calls.append((method, dict(params or {})))
            if method == "editMessageText":
                raise RuntimeError("edit failed")
            return {"message_id": 55}

        bot._telegram = flaky
        bot._handle({"message": {"chat": {"id": 7, "type": "private"}, "text": "hello"}})
        self.assertEqual([m for m, _ in bot.calls], ["sendMessage", "editMessageText", "sendMessage"])
        self.assertIn("Suspicious", bot.calls[-1][1]["text"])


class MessageContentTests(unittest.TestCase):
    """What the bot reads besides plain text: captions, hidden links, recordings without words."""

    class RulesAI(FakeAI):
        def analyze(self, text):
            self.calls.append(text)
            return analyze_baseline(text)

    class Mute(RulesAI):
        def transcribe(self, audio, filename, content_type):
            raise RuntimeError("Local transcription returned an empty transcript")

    class Detector:
        def __init__(self, label, score):
            self.result = {"label": label, "score": score, "windows": 1, "model": "team-wavlm-logreg"}

        def analyze_telegram_audio(self, audio):
            return self.result

    def handle(self, message, ai=None, detector=None, download=b"audio", language="ru"):
        """Process one private message; return (texts sent to the AI, final reply)."""
        ai = ai or self.RulesAI()
        bot = TelegramBot("test-token", ai=ai, transcriber=ai, voice_detector=detector)
        bot.voice_detection_enabled = detector is not None
        sent = []

        def fake_telegram(method, params=None, timeout=40.0):
            sent.append(dict(params or {}))
            return {"message_id": 55}

        bot._telegram = fake_telegram
        bot._download_voice = mock.Mock(side_effect=download) if isinstance(download, Exception) else lambda file_id: download
        self.log = io.StringIO()
        with contextlib.redirect_stdout(self.log):
            bot._handle({"message": {"chat": {"id": 7, "type": "private"}, "from": {"language_code": language}, **message}})
        return ai.calls, sent[-1]["text"]

    def test_photo_caption_is_checked_and_the_limit_is_stated(self):
        calls, reply = self.handle({"photo": [{"file_id": "p"}], "caption": "Срочно скажите код из смс"})
        self.assertEqual(calls, ["Срочно скажите код из смс"])
        self.assertTrue(reply.startswith("VoiceShield: Мошенничество"))
        self.assertIn("Само изображение или файл бот не анализирует", reply)

    def test_photo_without_caption_is_still_unsupported(self):
        calls, reply = self.handle({"photo": [{"file_id": "p"}]})
        self.assertEqual((calls, reply), ([], UI["ru"]["unsupported"]))

    def test_plain_text_gets_no_caption_note(self):
        _, reply = self.handle({"text": "Привет, как дела?"})
        self.assertNotIn("подпись", reply)

    def test_address_behind_a_text_link_is_checked(self):
        entities = [{"type": "bold", "offset": 0, "length": 3}, {"type": "text_link", "offset": 12, "length": 5, "url": "https://bonus.example/login"}]
        calls, reply = self.handle({"text": "Подробности здесь", "entities": entities})
        self.assertEqual(calls, ["Подробности здесь\nhttps://bonus.example/login"])
        self.assertTrue(reply.startswith("VoiceShield: Подозрительно"))
        calls, _ = self.handle({"photo": [{}], "caption": "Подробности здесь", "caption_entities": entities})
        self.assertIn("https://bonus.example/login", calls[0])

    def test_malformed_or_repeated_entities_are_harmless(self):
        link = {"type": "text_link", "url": "https://a.example"}
        self.assertEqual(message_text({"text": "hi", "entities": [link, link, None, {"type": "text_link"}, {"type": "text_link", "url": 5}]}), "hi\nhttps://a.example")
        self.assertEqual(message_text({"text": "see https://a.example", "entities": [link]}), "see https://a.example")
        self.assertEqual(message_text({"text": "hi", "entities": "broken"}), "hi")
        self.assertEqual(message_text({"caption": "  "}), "")

    def test_video_caption_and_speech_are_judged_together(self):
        calls, reply = self.handle({"video": {"file_id": "v"}, "caption": "Переведите деньги на карту"})
        self.assertEqual(calls, ["Переведите деньги на карту\nTranscript text"])
        self.assertIn("Расшифровка: Transcript text", reply)

    def test_scam_caption_survives_a_recording_without_speech(self):
        calls, reply = self.handle({"video": {"file_id": "v"}, "caption": "Срочно скажите код из смс"}, ai=self.Mute())
        self.assertTrue(reply.startswith("VoiceShield: Мошенничество"))
        self.assertIn(UI["ru"]["no_speech"], reply)

    def test_scam_caption_survives_a_video_that_is_too_large(self):
        _, reply = self.handle({"video": {"file_id": "v"}, "caption": "Срочно скажите код из смс"}, download=RuntimeError("too large"))
        self.assertTrue(reply.startswith("VoiceShield: Мошенничество"))

    def test_too_large_recording_is_explained_without_downloading_it(self):
        for language in UI:
            with self.subTest(language=language):
                _, reply = self.handle({"video": {"file_id": "v", "file_size": 50_000_000}}, language=language, download=AssertionError("must not download"))
                self.assertEqual(reply, UI[language]["too_large"].format(limit=20))

    def test_voice_score_is_reported_when_no_words_are_recognized(self):
        for language in UI:
            with self.subTest(language=language):
                calls, reply = self.handle({"voice": {"file_id": "v"}}, ai=self.Mute(), detector=self.Detector("possible_synthetic", 0.97), language=language)
                self.assertEqual(calls, [])  # nothing to send to the AI
                self.assertTrue(reply.startswith(UI[language]["voice_only"]))
                self.assertIn("97%", reply)
                for label in UI[language]["labels"].values():
                    self.assertNotIn(f"VoiceShield: {label}", reply)  # never "Safe" for unheard content

    def test_recording_with_nothing_to_report_is_still_an_error(self):
        _, reply = self.handle({"voice": {"file_id": "v"}}, ai=self.Mute(), detector=self.Detector("uncertain", None))
        self.assertEqual(reply, UI["ru"]["error"])

    def test_failures_never_log_message_content(self):
        self.handle({"video": {"file_id": "v"}, "caption": "Срочно скажите код из смс"}, ai=self.Mute())
        self.assertNotIn("скажите", self.log.getvalue())

    def test_help_command_explains_the_bot(self):
        for text in ("/help", "/start", "/start ref123", "/help@VoiceShieldBot"):
            with self.subTest(text=text):
                self.assertEqual(self.handle({"text": text}), ([], UI["ru"]["start"]))


class PollingBackoffTests(unittest.TestCase):
    def test_backoff_grows_and_is_capped(self):
        self.assertEqual([polling_backoff(n) for n in range(1, 8)], [3, 6, 12, 24, 48, 60, 60])

    def test_polling_survives_failures_and_resets_after_success(self):
        bot = TelegramBot("test-token", ai=FakeAI(), transcriber=FakeAI())
        results = [RuntimeError("down"), RuntimeError("down"), [], KeyboardInterrupt()]

        def fake_telegram(method, params=None, timeout=40.0):
            item = results.pop(0)
            if isinstance(item, BaseException):
                raise item
            return item

        bot._telegram = fake_telegram
        output = io.StringIO()
        with mock.patch("voiceshield.telegram_bot.time.sleep") as sleep, contextlib.redirect_stdout(output):
            bot.run()
        self.assertEqual([c.args[0] for c in sleep.call_args_list], [3.0, 6.0])
        self.assertIn("connection restored", output.getvalue())


class ParallelWorkTests(unittest.TestCase):
    """Runs the real polling loop against a fake Telegram. ``gate`` holds every transcription back."""

    def start(self, updates, transcribe=None):
        self.gate = threading.Event()
        self.transcribing = threading.Event()
        test = self

        class SlowAI(FakeAI):
            def transcribe(self, audio, filename, content_type):
                test.transcribing.set()
                if not test.gate.wait(10):
                    raise RuntimeError("test timed out")
                return "Transcript text"

        ai = SlowAI()
        bot = TelegramBot("test-token", ai=ai, transcriber=ai)
        bot.voice_detection_enabled = False
        bot._download_voice = lambda file_id: b"audio"
        self.sent, self.changed = [], threading.Condition()
        batches = [updates]
        self.stop = threading.Event()

        def fake_telegram(method, params=None, timeout=40.0):
            if method == "getUpdates":
                if batches:
                    return batches.pop()
                test.stop.wait(10)
                raise KeyboardInterrupt
            with self.changed:
                self.sent.append((params["chat_id"], method, params["text"]))
                self.changed.notify_all()
            return {"message_id": 1}

        bot._telegram = fake_telegram
        self.thread = threading.Thread(target=bot.run, daemon=True)
        self.thread.start()
        self.addCleanup(self.finish)
        return bot

    def finish(self):
        self.gate.set()
        self.stop.set()
        self.thread.join(10)
        self.assertFalse(self.thread.is_alive())

    def wait_for(self, condition):
        with self.changed:
            self.assertTrue(self.changed.wait_for(lambda: condition(self.sent), timeout=10), self.sent)

    @staticmethod
    def message(chat, **content):
        return {"update_id": 1, "message": {"chat": {"id": chat, "type": "private"}, "from": {"language_code": "en"}, **content}}

    def setUp(self):
        output = contextlib.redirect_stdout(io.StringIO())
        output.__enter__()
        self.addCleanup(output.__exit__, None, None, None)

    def verdicts(self, chat):
        return [text for who, method, text in self.sent if who == chat and method == "editMessageText"]

    def test_text_is_answered_while_recordings_are_still_in_work(self):
        self.start([self.message(1, voice={"file_id": "a"}), self.message(2, voice={"file_id": "b"}), self.message(3, text="hello")])
        self.wait_for(lambda sent: self.verdicts(3))
        self.assertEqual(self.verdicts(1) + self.verdicts(2), [])
        # The second recording waits in the queue, but its sender already sees the "checking" note.
        self.wait_for(lambda sent: any(who == 2 and "Transcribing" in text for who, _, text in sent))

    def test_stopping_finishes_messages_already_received(self):
        bot = self.start([self.message(chat, voice={"file_id": "a"}) for chat in (1, 2, 3)])
        self.assertTrue(self.transcribing.wait(10))
        self.finish()
        self.assertEqual([len(self.verdicts(chat)) for chat in (1, 2, 3)], [1, 1, 1])
        self.assertEqual((bot._pending, bot._warned), ({}, set()))  # no chat ids kept once the work is done

    def test_one_chat_cannot_fill_the_queue(self):
        self.start([self.message(1, voice={"file_id": "a"}) for _ in range(MAX_PENDING_PER_CHAT + 3)] + [self.message(2, text="hello")])
        self.wait_for(lambda sent: self.verdicts(2))
        self.finish()
        self.assertEqual(len(self.verdicts(1)), MAX_PENDING_PER_CHAT)
        self.assertEqual([text for who, _, text in self.sent if text == UI["en"]["busy"]], [UI["en"]["busy"]])  # told once

    def test_failed_message_does_not_leak_its_place_in_the_queue(self):
        bot = self.start([])
        bot._handle = mock.Mock(side_effect=RuntimeError("broken"))
        for _ in range(60):  # more than MAX_PENDING
            bot._dispatch(self.message(9, text="hello"))
            self.wait_for(lambda sent: not bot._pending or len(sent) > 0)
            while bot._pending:
                pass
        self.assertEqual(self.sent[0][2], UI["en"]["error"])
        self.assertEqual((bot._pending, bot._slots._value), ({}, bot._slots._initial_value))


class TelegramFailureTests(unittest.TestCase):
    def bot(self):
        return TelegramBot("secret-token", ai=FakeAI(), transcriber=FakeAI())

    def run_with(self, *failures):
        output = io.StringIO()
        with mock.patch("voiceshield.telegram_bot.urlopen", side_effect=failures), mock.patch("voiceshield.telegram_bot.time.sleep") as sleep, \
                contextlib.redirect_stdout(output):
            try:
                self.bot().run()
                error = None
            except RuntimeError as exc:
                error = str(exc)
        return error, output.getvalue(), sleep.call_count

    @staticmethod
    def http(code, body=b""):
        return HTTPError("https://example.test", code, "error", {}, io.BytesIO(body))

    def test_wrong_token_stops_the_bot_with_an_explanation(self):
        for code in (401, 404):
            with self.subTest(code=code):
                error, output, sleeps = self.run_with(self.http(code))
                self.assertIn("TELEGRAM_BOT_TOKEN", error)
                self.assertNotIn("secret-token", error + output)
                self.assertEqual(sleeps, 0)

    def test_second_copy_of_the_bot_is_named_and_retried(self):
        error, output, sleeps = self.run_with(self.http(409), KeyboardInterrupt())
        self.assertIsNone(error)
        self.assertIn("another copy", output)
        self.assertEqual(sleeps, 1)

    def test_reply_is_repeated_after_the_pause_telegram_asks_for(self):
        ok = mock.MagicMock()
        ok.__enter__.return_value.read.return_value = b'{"ok": true, "result": {"message_id": 1}}'
        busy = self.http(429, b'{"ok": false, "parameters": {"retry_after": 7}}')
        with mock.patch("voiceshield.telegram_bot.urlopen", side_effect=[busy, ok]), mock.patch("voiceshield.telegram_bot.time.sleep") as sleep:
            self.assertEqual(self.bot()._telegram("sendMessage", {"chat_id": 1, "text": "hi"}), {"message_id": 1})
        sleep.assert_called_once_with(7.0)
        with mock.patch("voiceshield.telegram_bot.urlopen", side_effect=[self.http(400)]), self.assertRaises(TelegramError) as caught:
            self.bot()._telegram("sendMessage", {})
        self.assertEqual(caught.exception.code, 400)

    def test_invalid_size_limit_is_explained(self):
        with mock.patch.dict(os.environ, {"TELEGRAM_BOT_TOKEN": "t", "AI_API_KEY": "k", "AI_MODEL": "m", "MAX_AUDIO_BYTES": "20MB"}), \
                self.assertRaisesRegex(RuntimeError, "MAX_AUDIO_BYTES"):
            run_from_environment()

if __name__ == "__main__":
    unittest.main()
