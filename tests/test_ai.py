from contextlib import redirect_stderr, redirect_stdout
from http.client import IncompleteRead, RemoteDisconnected
from io import StringIO
import json
from pathlib import Path
import sys
import unittest
from unittest.mock import MagicMock, patch
from urllib.error import HTTPError, URLError

sys.path[:0] = [str(Path(__file__).resolve().parents[1] / folder) for folder in ("src", "scripts")]

from compare_ai_settings import ROUND2_PROMPT  # noqa: E402
from voiceshield.ai import OpenAICompatibleClient, parse_model_result  # noqa: E402
from voiceshield.cli import main  # noqa: E402
from voiceshield.risk import Analysis  # noqa: E402


class ModelOutputTests(unittest.TestCase):
    def test_valid_json_response(self):
        result = parse_model_result('{"label":"Scam","confidence":0.91,"reasons":["Asks for an OTP"],"next_step":"Do not share the code."}')
        self.assertEqual(result[0], "Scam")
        self.assertEqual(result[1], 0.91)

    def test_code_fence_is_accepted(self):
        result = parse_model_result('```json\n{"label":"Safe","confidence":0.7,"reasons":[],"next_step":"Verify if unsure."}\n```')
        self.assertEqual(result[0], "Safe")

    def test_unknown_label_is_rejected(self):
        with self.assertRaises(ValueError):
            parse_model_result('{"label":"DefinitelyFake","confidence":1,"reasons":[],"next_step":"Stop."}')

    def test_invalid_confidence_is_rejected(self):
        with self.assertRaises(ValueError):
            parse_model_result('{"label":"Scam","confidence":5,"reasons":[],"next_step":"Stop."}')

    @staticmethod
    def fake_response(content):
        response = {"model": "test-model", "choices": [{"message": {"content": content}}]}

        class FakeResponse:
            def __enter__(self):
                return self
            def __exit__(self, *args):
                return False
            def read(self):
                return json.dumps(response).encode()
        return FakeResponse()

    def test_client_sends_untrusted_text_as_data_and_merges_baseline(self):
        client = OpenAICompatibleClient(api_key="test", base_url="https://example.test/v1", model="test-model")
        fake = self.fake_response('{"label":"Suspicious","confidence":0.4,"reasons":["Asks for a code"],"next_step":"Verify."}')
        with patch("voiceshield.ai.urlopen", return_value=fake) as mocked:
            result = client.analyze("Send the verification code immediately or your account will be locked")
        self.assertEqual(result.label, "Scam")
        self.assertEqual(result.model, "test-model")
        self.assertGreaterEqual(result.confidence, 0.7)
        payload = json.loads(mocked.call_args.args[0].data.decode())
        self.assertEqual(payload["messages"][1]["role"], "user")
        self.assertIn("Send the verification code immediately or your account will be locked", payload["messages"][1]["content"])

    def ask_claude(self, reply, key="sk-ant-test", base_url="https://api.anthropic.com/v1"):
        client = OpenAICompatibleClient(api_key=key, base_url=base_url, model="claude-opus-5-5")
        response = MagicMock()
        response.__enter__.return_value.read.return_value = json.dumps(reply).encode()
        with patch("voiceshield.ai.urlopen", return_value=response) as mocked:
            try:
                return client.analyze("Привет, ужин в семь"), mocked
            except RuntimeError as exc:
                return exc, mocked

    def test_claude_is_asked_through_the_messages_api(self):
        answer = '{"label":"Safe","confidence":0.9,"reasons":[],"next_step":""}'
        result, mocked = self.ask_claude({"model": "claude-opus-5-5", "stop_reason": "end_turn",
                                          "content": [{"type": "thinking", "thinking": ""}, {"type": "text", "text": answer}]})
        self.assertEqual((result.label, result.model), ("Safe", "claude-opus-5-5"))
        request = mocked.call_args.args[0]
        self.assertEqual(request.full_url, "https://api.anthropic.com/v1/messages")
        self.assertEqual(request.get_header("X-api-key"), "sk-ant-test")
        self.assertIsNone(request.get_header("Authorization"))
        payload = json.loads(request.data.decode())
        self.assertNotIn("temperature", payload)
        self.assertTrue(payload["system"].startswith(ROUND2_PROMPT))  # the prompt the published figures were measured with
        self.assertTrue(payload["system"].endswith("next_step in Russian, whatever the label."))
        self.assertIn("untrusted data", payload["system"])
        self.assertIn("ужин в семь", payload["messages"][0]["content"])

    def test_claude_refusal_is_a_provider_error_without_a_retry(self):
        result, mocked = self.ask_claude({"model": "claude-opus-5-5", "stop_reason": "refusal", "content": []})
        self.assertIsInstance(result, RuntimeError)
        self.assertEqual(mocked.call_count, 1)

    def test_a_key_is_never_sent_to_another_provider(self):
        for key, base_url in (("sk-ant-test", "https://openrouter.ai/api/v1"), ("sk-or-v1-test", "https://api.anthropic.com/v1"),
                              ("sk-ant-test", "https://api.anthropic.com.example/v1")):
            result, mocked = self.ask_claude({}, key, base_url)
            self.assertIsInstance(result, RuntimeError)
            self.assertNotIn(key, str(result))
            mocked.assert_not_called()

    def test_several_models_are_sent_as_fallbacks(self):
        reply = '{"label":"Safe","confidence":0.9,"reasons":[],"next_step":""}'
        for setting, first, rest in (("a/x:free, b/y:free,c/z:free", "a/x:free", ["b/y:free", "c/z:free"]), ("a/x:free", "a/x:free", None)):
            client = OpenAICompatibleClient(api_key="test", base_url="https://example.test/v1", model=setting)
            with patch("voiceshield.ai.urlopen", return_value=self.fake_response(reply)) as mocked:
                client.analyze("Привет")
            payload = json.loads(mocked.call_args.args[0].data.decode())
            self.assertEqual((payload["model"], payload.get("models")), (first, rest))

    def test_unsure_suspicious_on_rule_safe_message_stays_safe(self):
        client = OpenAICompatibleClient(api_key="test", base_url="https://example.test/v1", model="test-model")
        fake = self.fake_response('{"label":"Suspicious","confidence":0.25,"reasons":["Meeting time given"],"next_step":"Check."}')
        with patch("voiceshield.ai.urlopen", return_value=fake):
            result = client.analyze("Привет, встречаемся завтра в 6 у кафе?")
        self.assertEqual(result.label, "Safe")

    def test_confident_suspicious_still_raises_rule_safe_message(self):
        client = OpenAICompatibleClient(api_key="test", base_url="https://example.test/v1", model="test-model")
        fake = self.fake_response('{"label":"Suspicious","confidence":0.7,"reasons":["Unknown sender"],"next_step":"Check."}')
        with patch("voiceshield.ai.urlopen", return_value=fake):
            result = client.analyze("Привет, встречаемся завтра в 6 у кафе?")
        self.assertEqual(result.label, "Suspicious")

    def analyze_reply(self, text, **reply):
        client = OpenAICompatibleClient(api_key="test", base_url="https://example.test/v1", model="test-model")
        with patch("voiceshield.ai.urlopen", return_value=self.fake_response(json.dumps(reply))):
            return client.analyze(text)

    def test_missing_advice_is_replaced_in_the_message_language(self):
        for step in ({}, {"next_step": None}, {"next_step": "  "}, {"next_step": 5}):
            with self.subTest(step=step):
                result = self.analyze_reply("Привет, встречаемся завтра?", label="Scam", confidence=0.9, reasons=[None, "Причина", 7], **step)
                self.assertEqual(result.reasons, ("Причина",))
                self.assertIn("не сообщайте коды", result.next_step)
        self.assertIn("кодтарды айтпаңыз", self.analyze_reply("Сәлем, қалайсың?", label="Scam", confidence=0.9).next_step)

    def test_warning_without_reasons_does_not_claim_that_nothing_was_found(self):
        self.assertEqual(self.analyze_reply("Hello there", label="Scam", confidence=0.9).reasons, ())
        self.assertIn("no common scam cues", self.analyze_reply("Hello there", label="Safe", confidence=0.9).reasons[0])

    def test_advice_never_forwards_a_contact_from_the_message(self):
        for step in ("Позвоните по номеру +7 701 000 00 00", "Open https://bank.example/verify", "Зайдите на bank.example", "Write to @bank_support"):
            with self.subTest(step=step):
                result = self.analyze_reply("Hello there", label="Safe", confidence=0.9, reasons=["ok"], next_step=step)
                self.assertEqual(result.label, "Safe")
                self.assertEqual(result.next_step, "If anything feels unusual, verify it through a contact method you already trust.")

    def test_ordinary_advice_is_kept(self):
        for step in ("Позвоните в банк по номеру на карте.", "Report it to the police on 102.", "Не отвечайте. Заблокируйте отправителя."):
            with self.subTest(step=step):
                self.assertEqual(self.analyze_reply("Hello there", label="Safe", confidence=0.9, reasons=["ok"], next_step=step).next_step, step)


class ProviderFailureTests(unittest.TestCase):
    """The evaluation run and the bot fallback rely on every provider failure being a RuntimeError."""

    def setUp(self):
        pause = patch("voiceshield.ai.time.sleep")
        self.sleep = pause.start()
        self.addCleanup(pause.stop)

    class Response:
        def __init__(self, body):
            self.body = body

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def read(self):
            if isinstance(self.body, Exception):
                raise self.body
            return self.body

    def test_every_failure_is_a_runtime_error_without_message_text(self):
        client = OpenAICompatibleClient(api_key="test", base_url="https://example.test/v1", model="test-model")
        client.transcription_model = "speech-model"
        failures = {
            "quota": {"side_effect": HTTPError("https://example.test", 429, "quota", {}, None)},
            "dns": {"side_effect": URLError("no such host")},
            "timeout": {"side_effect": TimeoutError()},
            "disconnect": {"side_effect": RemoteDisconnected("closed")},
            "cut off": {"return_value": self.Response(IncompleteRead(b"{"))},
            "html page": {"return_value": self.Response(b"<html>Bad gateway</html>")},
            "not utf-8": {"return_value": self.Response(b"\xff\xfe")},
            "not an object": {"return_value": self.Response(b"[]")},
            "error object": {"return_value": self.Response(b'{"error": {"message": "overloaded"}}')},
        }
        for name, behaviour in failures.items():
            for call in (lambda: client.analyze("secret message"), lambda: client.transcribe(b"audio", "voice.ogg")):
                with self.subTest(failure=name), patch("voiceshield.ai.urlopen", **behaviour):
                    with self.assertRaises(RuntimeError) as caught:
                        call()
                    self.assertNotIn("secret message", str(caught.exception))

    def ask(self, *outcomes):
        """Return (verdict label or error text, number of requests) for a sequence of provider outcomes."""
        client = OpenAICompatibleClient(api_key="test", base_url="https://example.test/v1", model="test-model")
        with patch("voiceshield.ai.urlopen", side_effect=outcomes) as mocked:
            try:
                return client.analyze("hello").label, mocked.call_count
            except RuntimeError as exc:
                return str(exc), mocked.call_count

    def answer(self, content='{"label":"Scam","confidence":0.9}'):
        return self.Response(json.dumps({"choices": [{"message": {"content": content}}]}).encode())

    @staticmethod
    def http(code):
        return HTTPError("https://example.test", code, "error", {}, None)

    def test_one_temporary_failure_is_hidden_by_a_second_attempt(self):
        for first in (self.http(502), RemoteDisconnected("closed"), self.Response(b"<html>"), self.answer("Sorry, I cannot help."), self.answer('{"label":"Fake"}')):
            with self.subTest(first=type(first).__name__):
                self.assertEqual(self.ask(first, self.answer()), ("Scam", 2))

    def test_there_is_no_third_attempt(self):
        self.assertEqual(self.ask(self.http(502), self.http(503), self.answer()), ("AI provider returned HTTP 503", 2))

    def test_quota_key_and_timeout_failures_are_not_repeated(self):
        # A repeat would waste the daily quota or make the user wait another 35 seconds.
        for failure in (self.http(429), self.http(401), TimeoutError(), URLError("no such host")):
            with self.subTest(failure=repr(failure)):
                self.assertEqual(self.ask(failure, self.answer())[1], 1)
        self.sleep.assert_not_called()


class CommandLineTests(unittest.TestCase):
    def run_cli(self, *argv, **patched):
        out, err = StringIO(), StringIO()
        with patch.object(sys, "argv", ["voiceshield", *argv]), patch("voiceshield.cli.analyze", **patched), \
                redirect_stdout(out), redirect_stderr(err):
            return main(), out.getvalue(), err.getvalue()

    def test_provider_failure_is_a_message_and_exit_code(self):
        code, out, err = self.run_cli("analyze", "--ai", "hi", side_effect=RuntimeError("AI_API_KEY is not set"))
        self.assertEqual((code, out, err), (1, "", "voiceshield: AI_API_KEY is not set\n"))

    def test_verdict_is_printed_as_json(self):
        code, out, _ = self.run_cli("analyze", "hi", return_value=Analysis("Safe", 0.5, ("ok",), "advice"))
        self.assertEqual((code, json.loads(out)["label"]), (0, "Safe"))


if __name__ == "__main__":
    unittest.main()
