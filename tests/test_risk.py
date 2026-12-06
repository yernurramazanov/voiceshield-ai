import sys
from pathlib import Path
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from voiceshield.risk import analyze_baseline  # noqa: E402


class BaselineTests(unittest.TestCase):
    def test_urgent_code_and_money_is_scam(self):
        result = analyze_baseline("Срочно отправьте код из SMS, иначе карту заблокируют и деньги пропадут")
        self.assertEqual(result.label, "Scam")
        self.assertTrue(result.reasons)

    def test_kazakh_transfer_and_otp_is_scam(self):
        result = analyze_baseline("Қазір ақша аударыңыз, растау кодын айтыңыз")
        self.assertEqual(result.label, "Scam")

    def test_benign_message_is_not_automatically_scam(self):
        result = analyze_baseline("Сәлем! Ертең сабақтан кейін кездесеміз бе?")
        self.assertEqual(result.label, "Safe")

    def test_empty_message_is_uncertain(self):
        self.assertEqual(analyze_baseline(" ").label, "Suspicious")

    def test_new_number_is_suspicious(self):
        result = analyze_baseline("Привет, я поменял номер. Можешь написать мне в WhatsApp?")
        self.assertEqual(result.label, "Suspicious")

    def test_english_link_is_suspicious(self):
        result = analyze_baseline("Your delivery is delayed. Check the link in the notification.")
        self.assertEqual(result.label, "Suspicious")

    def test_advice_matches_message_language(self):
        result = analyze_baseline("Срочно отправьте код из SMS")
        self.assertIn("не сообщайте коды", result.next_step)


if __name__ == "__main__":
    unittest.main()
