import sys
from pathlib import Path
import unittest
from unittest.mock import patch
import json

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from voiceshield.ai import OpenAICompatibleClient, parse_model_result  # noqa: E402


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


if __name__ == "__main__":
    unittest.main()
