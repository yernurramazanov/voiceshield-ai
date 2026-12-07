"""Explainable multilingual baseline for common social-engineering cues."""

from __future__ import annotations

from dataclasses import dataclass
import math
import re
from typing import Literal

Label = Literal["Safe", "Suspicious", "Scam"]


@dataclass(frozen=True)
class Analysis:
    label: Label
    confidence: float
    reasons: tuple[str, ...]
    next_step: str
    source: str = "rules"
    model: str | None = None


_CUES: tuple[tuple[str, int, tuple[str, ...]], ...] = (
    ("urgent_pressure", 2, (
        r"\bсрочно\b", r"\bнемедленно\b", r"\bпрямо сейчас\b", r"\bпоследн(?:ий|яя) шанс\b",
        r"\bтез арада\b", r"\bқазір\b", r"\bдереу\b", r"\bсоңғы мүмкіндік\b",
        r"\burgent(?:ly)?\b", r"\bimmediately\b", r"\bright now\b", r"\blast chance\b",
    )),
    ("money_or_transfer", 2, (
        r"\bперевед(?:и|ите|ите мне|и мне|ите деньги)\b", r"\bскинь(?:те)? деньги\b", r"\bоплат(?:и|ите)\b",
        r"\bкарта\b", r"\bденьги\b", r"\bнеси[ң]? ақша\b", r"\bақша\b", r"\bаудар(?:ым|ыңыз|)\b", r"\bтөлем\b",
        r"\btransfer (?:the )?money\b", r"\bsend (?:me )?money\b", r"\bwire transfer\b", r"\bpay now\b", r"\bbank account\b",
    )),
    ("secret_or_code_request", 3, (
        r"\bкод(?: из смс| подтверждения| из сообщения)?\b", r"\bпарол[ья]\b", r"\bcvv\b", r"\bпин-код\b", r"\bсмс-код\b",
        r"\bsms код\b", r"\bқұпиясөз\b", r"\bрастау код\w*\b", r"\bкод\w*\b", r"\bбір реттік код\b",
        r"\bcode\b", r"\bone[- ]time code\b", r"\bverification code\b", r"\bpassword\b", r"\botp\b", r"\bsecurity code\b",
    )),
    ("threat_or_account_lock", 2, (
        r"\bшот(?:ыңыз)? бұғатталады\b", r"\bкарта.{0,20}заблокир\w*\b", r"\bсч[её]т.{0,20}заблокир\w*\b",
        r"\bаккаунт.{0,20}закро\w*\b", r"\bбұғаттал\w*\b", r"\bblock(?:ed)?\b.{0,20}\baccount\b",
        r"\baccount.{0,20}\b(?:locked|suspended|closed)\b", r"\bverify now or\b",
    )),
    ("impersonation_or_secret", 1, (
        r"\bмама\b", r"\bсын(?:ым)?\b", r"\bдочь\b", r"\bвнук\b", r"\bбанк\b", r"\bполиция\b",
        r"\bанам\b", r"\bбалам\b", r"\bбанк қызметкері\b", r"\bполиция\b", r"\bmom\b", r"\bmother\b", r"\bson\b", r"\bdaughter\b", r"\bbank agent\b",
    )),
    ("suspicious_link_or_install", 2, (
        r"https?://", r"\bсілтем\w*\b", r"\bссылк\w*\b", r"\blink\b", r"\bустановите приложение\b",
        r"\bclick (?:this )?link\b", r"\binstall (?:this )?app\b", r"\blog ?in here\b",
    )),
    ("unusual_contact_or_loan_request", 2, (
        r"\bнов(?:ый|ая) номер\b", r"\bпоменял номер\b", r"\bсменил номер\b", r"\bновый телефон\b",
        r"\bжаңа нөмір\b", r"\bжаңа телефон\b", r"\bnew number\b", r"\bnew phone\b",
        r"\bодолжи(?:те)?\b", r"\bодолжить\b", r"\bза[её]м\b", r"\blend me\b", r"\bborrow some money\b", r"\bloan me\b",
    )),
    ("unverified_callback_request", 2, (
        r"\bперезвоните?\b.{0,45}\bномеру?\b", r"\bпо номеру из сообщения\b", r"\bхабарламадағы нөмірге\b",
        r"\bcall back\b.{0,40}\bnumber\b", r"\bphone the number in this message\b",
    )),
)

_CUE_NAMES = {
    "urgent_pressure": {"ru": "давление срочностью", "kk": "асығыстыққа қысым жасау", "en": "urgent pressure"},
    "money_or_transfer": {"ru": "просьба о деньгах или переводе", "kk": "ақша аударуды сұрау", "en": "money or transfer request"},
    "secret_or_code_request": {"ru": "запрос секретного кода или пароля", "kk": "құпия кодты немесе құпиясөзді сұрау", "en": "secret code or password request"},
    "threat_or_account_lock": {"ru": "угроза или сообщение о блокировке аккаунта", "kk": "қорқыту немесе аккаунтты бұғаттау туралы хабарлама", "en": "threat or account-lock claim"},
    "impersonation_or_secret": {"ru": "возможная имитация знакомого или организации", "kk": "таныс адам не ұйым атынан сөйлеу белгісі", "en": "possible impersonation"},
    "suspicious_link_or_install": {"ru": "подозрительная ссылка или установка приложения", "kk": "күдікті сілтеме немесе қосымша орнату", "en": "suspicious link or app installation"},
    "unusual_contact_or_loan_request": {"ru": "необычный контакт или просьба одолжить деньги", "kk": "бейтаныс нөмірден хабарласу немесе қарыз сұрау", "en": "unusual contact or loan request"},
    "unverified_callback_request": {"ru": "просьба перезвонить по непроверенному номеру", "kk": "тексерілмеген нөмірге қайта қоңырау шалу сұрауы", "en": "request to call back an unverified number"},
}
_ADVICE = {
    "ru": {
        "safe": "Если сообщение кажется необычным, проверьте его через контакт, которому уже доверяете.",
        "suspicious": "Остановитесь. Не отправляйте деньги или коды; свяжитесь с человеком или организацией по знакомому номеру.",
        "scam": "Не отвечайте, не открывайте ссылки, не переводите деньги и не сообщайте коды. Проверьте запрос независимо и заблокируйте отправителя.",
    },
    "kk": {
        "safe": "Хабарлама күмән тудырса, бұрыннан сенетін байланыс арнасы арқылы тексеріңіз.",
        "suspicious": "Асықпаңыз. Ақша не код жібермеңіз; таныс нөмір арқылы адаммен немесе ұйыммен қайта байланысыңыз.",
        "scam": "Жауап бермеңіз, сілтемені ашпаңыз, ақша аудармаңыз және кодтарды айтпаңыз. Сұрауды бөлек арнамен тексеріп, жіберушіні бұғаттаңыз.",
    },
    "en": {
        "safe": "If anything feels unusual, verify it through a contact method you already trust.",
        "suspicious": "Pause. Do not send money or codes; contact the person or organization using a number you already know.",
        "scam": "Do not reply, open links, send money, or share codes. Verify independently and report/block the sender.",
    },
}


def _language(text: str) -> str:
    if any(char in text for char in "әғқңөұүһіӘҒҚҢӨҰҮҺІ"):
        return "kk"
    if re.search(r"[а-яёА-ЯЁ]", text):
        return "ru"
    return "en"


def analyze_baseline(text: str) -> Analysis:
    """Return a rule-based reference result; never executes or follows message text."""
    cleaned = text.strip()
    language = _language(cleaned)
    if not cleaned:
        return Analysis("Suspicious", 0.0, ("Нет текста для анализа." if language == "ru" else "Талдауға мәтін жоқ." if language == "kk" else "No message text was available to analyze.",), _ADVICE[language]["suspicious"])

    lowered = cleaned.casefold()
    found: list[str] = []
    score = 0
    for cue_name, weight, patterns in _CUES:
        if any(re.search(pattern, lowered, flags=re.IGNORECASE) for pattern in patterns):
            found.append(cue_name)
            score += weight

    if score >= 5:
        label: Label = "Scam"
        confidence = min(0.62 + score * 0.035, 0.94)
        advice = _ADVICE[language]["scam"]
    elif score >= 2:
        label = "Suspicious"
        confidence = min(0.52 + score * 0.045, 0.79)
        advice = _ADVICE[language]["suspicious"]
    else:
        label = "Safe"
        confidence = 0.58 if not found else 0.51
        advice = _ADVICE[language]["safe"]

    if found:
        reasons = tuple(
            f"Признак: {_CUE_NAMES[cue][language]}." if language == "ru"
            else f"Белгі: {_CUE_NAMES[cue][language]}." if language == "kk"
            else f"Message contains a {_CUE_NAMES[cue][language]} signal."
            for cue in found[:4]
        )
    else:
        reasons = (("В коротком сообщении не найдено типичных признаков мошенничества." if language == "ru" else "Қысқа мәтінде алаяқтықтың жиі кездесетін белгілері табылмады." if language == "kk" else "The baseline found no common scam cues in this short text."),)
    return Analysis(label, round(confidence, 2), reasons, advice)


_VOICE_REASON = {
    "ru": "Голос похож на синтезированный (оценка {score:.0%}). Мошенники подделывают голоса родственников.",
    "kk": "Дауыс жасанды сияқты (бағасы {score:.0%}). Алаяқтар туыстардың дауысын жасайды.",
    "en": "The voice sounds synthetic (score {score:.0%}). Scammers clone relatives' voices.",
}


def combine_with_voice(result: Analysis, voice_signal: dict[str, object] | None, text: str = "") -> Analysis:
    """Raise the verdict when the voice model flags synthetic speech; never lower it.

    A synthetic-sounding voice plus any content warning becomes Scam; a synthetic voice
    with harmless content becomes Suspicious, because the caller may not be who they claim.
    A human-like or missing voice signal leaves the content verdict unchanged.
    """
    if not voice_signal or voice_signal.get("label") != "possible_synthetic":
        return result
    score = voice_signal.get("score")
    if isinstance(score, bool) or not isinstance(score, (float, int)) or not math.isfinite(score):
        return result
    language = _language(text)
    # Escalate to Scam only when the content itself carried a warning; empty text cannot.
    content_warned = bool(text.strip()) and result.label in ("Suspicious", "Scam")
    label: Label = "Scam" if content_warned else ("Scam" if result.label == "Scam" else "Suspicious")
    reasons = (_VOICE_REASON[language].format(score=float(score)), *result.reasons)[:4]
    next_step = result.next_step if result.label == label else _ADVICE[language]["scam" if label == "Scam" else "suspicious"]
    confidence = max(result.confidence, min(0.95, float(score)))
    return Analysis(label, round(confidence, 2), reasons, next_step, result.source + "+voice", result.model)
