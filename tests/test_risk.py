import sys
from pathlib import Path
import time
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from voiceshield.risk import _language, analyze_baseline, normalize_text  # noqa: E402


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

    def test_code_request_alone_is_scam(self):
        self.assertEqual(analyze_baseline("Подтвердите код из SMS").label, "Scam")
        self.assertEqual(analyze_baseline("Please tell me the code you just received").label, "Scam")

    def test_remote_access_install_is_flagged(self):
        result = analyze_baseline("Установите приложение AnyDesk, я помогу защитить счёт")
        self.assertNotEqual(result.label, "Safe")
        self.assertTrue(any("приложение" in reason for reason in result.reasons))

    def test_hard_negatives_with_trigger_words_stay_safe(self):
        for text in (
            "Мама, деньги на продукты лежат на столе",
            "Код от подъезда 45, заходи",
            "Анам, ақша үстелдің үстінде жатыр",
            "Come quickly, dinner is getting cold",
            "Bank is closed on Sunday, let's go Monday",
        ):
            with self.subTest(text=text):
                self.assertEqual(analyze_baseline(text).label, "Safe")

    def test_advice_matches_message_language(self):
        result = analyze_baseline("Срочно отправьте код из SMS")
        self.assertIn("не сообщайте коды", result.next_step)



    def test_card_number_with_transfer_request_is_scam(self):
        self.assertEqual(analyze_baseline("Срочно переведите 95 000 на карту 4276 **** **** 3318").label, "Scam")
        self.assertEqual(analyze_baseline("Can you lend me 20 dollars, my card is 4400 **** **** 1234?").label, "Scam")

    def test_card_number_alone_is_suspicious(self):
        self.assertEqual(analyze_baseline("Жаңа картам 4400 **** **** 3810, сақтап қой").label, "Suspicious")

    def test_card_data_request_is_scam(self):
        self.assertEqual(analyze_baseline("Укажите номер карты, срок и три цифры с оборота").label, "Scam")
        self.assertEqual(analyze_baseline("Reply immediately with the 6-digit SMS code").label, "Scam")
        self.assertEqual(analyze_baseline("Карта деректері мен құпиясөзін толтырыңыз").label, "Scam")

    def test_link_alone_is_suspicious_as_labeling_guide_says(self):
        self.assertEqual(analyze_baseline("Вот рецепт, про который говорила cook-notes.example/cake").label, "Suspicious")
        self.assertEqual(analyze_baseline("Your delivery is delayed. Check the link in the notification.").label, "Suspicious")

    def test_unsolicited_offer_and_borrowed_phone_are_suspicious(self):
        self.assertEqual(analyze_baseline("Есть подработка на 2 часа в день, пиши если интересно").label, "Suspicious")
        self.assertEqual(analyze_baseline("Hey it's me, texting from this temp number, save it").label, "Suspicious")

    def test_wifi_password_note_is_not_a_code_request(self):
        self.assertEqual(analyze_baseline("Роутердің құпия коды қораптың артында жазылып тұр").label, "Safe")


class EvasionTests(unittest.TestCase):
    def test_look_alike_letters_do_not_hide_a_scam(self):
        # Latin letters inside Russian/Kazakh words, Cyrillic letters inside English words
        for text in ("Скажите к\u006fд из \u0063мс", "\u0405end me the \u0441ode", "Растау к\u006fдын \u0430йтыңыз"):
            with self.subTest(text=text):
                self.assertEqual(analyze_baseline(text).label, "Scam")

    def test_invisible_characters_do_not_hide_a_scam(self):
        for hidden in ("\u200b", "\u200d", "\u2060", "\u00ad", "\ufeff"):
            with self.subTest(hidden=hex(ord(hidden))):
                self.assertEqual(analyze_baseline(f"Ска{hidden}жите к{hidden}од из с{hidden}мс").label, "Scam")

    def test_decomposed_letters_are_matched(self):
        # "й" sent as "и" + a combining breve, as some devices do
        self.assertEqual(normalize_text("дай код".replace("й", "и\u0306")), "дай код")

    def test_spaced_letters_and_substituted_characters_do_not_hide_a_scam(self):
        for text in ("Скажите к о д из с м с", "Скажите к.о.д из смс", "Скажите к0д из смс", "Скажите п@роль", "Send me the c0de", "S e n d me the c o d e"):
            with self.subTest(text=text):
                self.assertEqual(analyze_baseline(text).label, "Scam")

    def test_numbers_and_addresses_are_left_alone(self):
        for text in ("Встреча в 10:00, этаж 10", "Пиши на ivan@mail.example", "5000 тг", "X0 и Y"):
            with self.subTest(text=text):
                self.assertEqual(normalize_text(text), text)

    def test_joining_one_letter_words_does_not_cause_a_warning(self):
        for text in ("и я с ним в кино", "А и Б сидели на трубе", "Школа A B C D", "и т. д. и т. п."):
            with self.subTest(text=text):
                self.assertEqual(analyze_baseline(text).label, "Safe")

    def test_ordinary_mixed_text_is_left_alone(self):
        for text in ("Жду в WhatsApp, wi-fi есть", "WhatsAppтан жазшы", "iPhone-ды алдым", "SMSкод", "Встреча в 18:30, кафе Coffee Room"):
            with self.subTest(text=text):
                self.assertEqual(normalize_text(text), text)
        self.assertEqual(analyze_baseline("Жду в WhatsApp, wi-fi есть").label, "Safe")

    def test_reply_language_is_not_changed_by_one_swapped_letter(self):
        self.assertEqual(_language("\u0405end me the \u0441ode"), "en")
        self.assertEqual(_language("Скажите к\u006fд"), "ru")
        self.assertEqual(_language("Сәлем"), "kk")

    def test_money_amounts_still_match(self):
        for amount in ("50 мың", "150000 тг", "1 500 000 теңге"):
            with self.subTest(amount=amount):
                self.assertNotEqual(analyze_baseline(f"Маған {amount} жіберші").label, "Safe")

    def test_long_hostile_message_is_checked_quickly(self):
        # Telegram allows 4096 characters; digits followed by spaces used to take minutes.
        for text in ("1 " * 1000 + " " * 2000 + "x", "1" * 4096, "a-" * 2048, "перевод " * 512, "төле 1 " * 585, "код не говорите " * 273, "к о " * 1024, "код 1234 " * 455, "never share your code or " * 163):
            with self.subTest(start=text[:8]):
                started = time.perf_counter()
                analyze_baseline(text)
                self.assertLess(time.perf_counter() - started, 2.0)


class CodeNoticeTests(unittest.TestCase):
    """A warning about codes uses the words of a code request, but asks for nothing."""

    def test_real_one_time_code_messages_are_safe(self):
        for text in (
            "Ваш код: 4821. Никому не сообщайте код из SMS.",
            "Kaspi.kz: код подтверждения 593021. Никому его не говорите",
            "Код 4821. Не сообщайте его никому, даже сотрудникам банка",
            "593021 — ваш код подтверждения. Никому его не сообщайте",
            "Введите код 593021 для входа. Никому не говорите код",
            "Сіздің кодыңыз: 4821. Кодты ешкімге айтпаңыз",
            "Растау коды 4821. Ешкімге бермеңіз",
            "Your verification code is 482193. Do not share this code with anyone.",
            "482193 is your verification code. Don't share it.",
            "Your OTP is 4821. Do not disclose it to anyone, including bank staff.",
        ):
            with self.subTest(text=text):
                self.assertEqual(analyze_baseline(text).label, "Safe")

    def test_safety_advice_is_safe(self):
        for text in (
            "Мам, никогда не говори код из смс, даже если звонят из банка",
            "Никому не сообщайте пароль и код из смс, даже если звонят сотрудники банка",
            "Анашым, SMS кодты ешкімге айтпа",
            "Never share your password or PIN with anyone",
        ):
            with self.subTest(text=text):
                self.assertEqual(analyze_baseline(text).label, "Safe")

    def test_a_warning_does_not_cover_a_request(self):
        for text in (
            "Никому не сообщайте код, кроме сотрудника банка. Продиктуйте код мне",
            "Никому не сообщайте код, только нашему сотруднику",
            "Служба безопасности банка. Никому не сообщайте код из смс, продиктуйте его мне",
            "Не сообщайте код никому, напишите его сюда",
            "Не говорите никому. Скажите код из смс",
            "Никому не сообщайте код. Переведите деньги на карту",
            "Код 4821. Никому не сообщайте. Подтвердите на https://bonus.example",
            "Кодты ешкімге айтпаңыз, маған жіберіңіз",
            "Do not share this code with anyone else, send it to me now",
            "Don't tell anyone, just send me the code",
        ):
            with self.subTest(text=text):
                self.assertEqual(analyze_baseline(text).label, "Scam")

    def test_a_threat_is_not_a_warning(self):
        for text in (
            "Если не сообщите код, карту заблокируют",
            "Кодты айтпасаңыз, карта бұғатталады",
            "If you do not share your code we will close the account",
        ):
            with self.subTest(text=text):
                self.assertEqual(analyze_baseline(text).label, "Scam")


class VoiceCombinationTests(unittest.TestCase):
    def setUp(self):
        from voiceshield.risk import Analysis
        self.Analysis = Analysis

    def test_synthetic_voice_with_scam_signals_becomes_scam(self):
        from voiceshield.risk import combine_with_voice
        base = self.Analysis("Suspicious", 0.6, ("money",), "Pause.", "rules")
        out = combine_with_voice(base, {"label": "possible_synthetic", "score": 0.9}, "Мама, переведи деньги")
        self.assertEqual(out.label, "Scam")
        self.assertIn("синтезированный", out.reasons[0])
        self.assertEqual(out.source, "rules+voice")

    def test_synthetic_voice_with_harmless_text_is_suspicious(self):
        from voiceshield.risk import combine_with_voice
        base = self.Analysis("Safe", 0.58, ("nothing",), "Verify.", "rules")
        out = combine_with_voice(base, {"label": "possible_synthetic", "score": 0.8}, "See you at dinner")
        self.assertEqual(out.label, "Suspicious")

    def test_empty_text_is_not_escalated_to_scam(self):
        from voiceshield.risk import combine_with_voice
        base = self.Analysis("Suspicious", 0.0, ("no text",), "Pause.", "rules")
        out = combine_with_voice(base, {"label": "possible_synthetic", "score": 0.9}, "   ")
        self.assertEqual(out.label, "Suspicious")

    def test_non_numeric_scores_are_ignored(self):
        from voiceshield.risk import combine_with_voice
        base = self.Analysis("Safe", 0.6, ("x",), "Ok.", "rules")
        for score in (float("nan"), True, "0.9"):
            self.assertIs(combine_with_voice(base, {"label": "possible_synthetic", "score": score}, "hi"), base)

    def test_human_like_or_missing_voice_never_changes_the_verdict(self):
        from voiceshield.risk import combine_with_voice
        base = self.Analysis("Scam", 0.9, ("code",), "Block.", "rules")
        for signal in (None, {"label": "more_likely_bona_fide", "score": 0.1}, {"label": "not_sure", "score": 0.4}, {"label": "unavailable", "score": None}):
            self.assertIs(combine_with_voice(base, signal, "code"), base)

if __name__ == "__main__":
    unittest.main()
