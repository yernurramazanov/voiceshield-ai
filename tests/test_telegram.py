import sys
from pathlib import Path
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from voiceshield.risk import Analysis  # noqa: E402
from voiceshield.telegram_bot import TelegramBot  # noqa: E402


class FakeAI:
    def __init__(self):
        self.calls = []

    def analyze(self, text):
        self.calls.append(text)
        return Analysis("Suspicious", 0.7, ("Example signal",), "Verify independently.")


class TelegramPrivacyTests(unittest.TestCase):
    def bot(self):
        bot = TelegramBot("test-token", ai=FakeAI())
        bot.replies = []
        bot._reply = lambda chat_id, text: bot.replies.append((chat_id, text))
        return bot

    def test_group_message_is_not_analyzed(self):
        bot = self.bot()
        bot._handle({"message": {"chat": {"id": -1, "type": "group"}, "text": "send money now"}})
        self.assertEqual(bot.ai.calls, [])
        self.assertIn("private chat", bot.replies[0][1])

    def test_private_text_is_analyzed_and_replied_to(self):
        bot = self.bot()
        bot._handle({"message": {"chat": {"id": 7, "type": "private"}, "text": "hello"}})
        self.assertEqual(bot.ai.calls, ["hello"])
        self.assertEqual(bot.replies[0][0], 7)
        self.assertIn("Suspicious", bot.replies[0][1])


if __name__ == "__main__":
    unittest.main()
