"""Explainable multilingual baseline for common social-engineering cues."""

from __future__ import annotations

from dataclasses import dataclass
import math
import re
from typing import Literal
import unicodedata

Label = Literal["Safe", "Suspicious", "Scam"]


@dataclass(frozen=True)
class Analysis:
    label: Label
    confidence: float
    reasons: tuple[str, ...]
    next_step: str
    source: str = "rules"
    model: str | None = None


_REQUEST_RU = r"(?:скаж|назов|сообщ|продикту|отправ|пришл|скин|перешл|введ|ввест|дай|напиш|подтверд|укаж|заполн)\w*"
_REQUEST_KK = r"(?:айт|жібер|жаз(?!ыл)|бер|енгіз|сал|толтыр|раста)\w*"
_REQUEST_EN = r"(?:send|tell|share|give|read|forward|text|enter|type|confirm|verify|reply with)"
_SECRET_RU = r"(?:код\w*|парол\w*|пин-?код\w*|cvv|cvc|три цифр\w*|срок действия)"
_SECRET_KK = r"(?:код\w*|құпиясөз\w*|пин-?код\w*|cvv|үш сан\w*|карта деректер\w*)"
_SECRET_EN = r"(?:code|password|pin|otp|cvv|cvc|card details)"

# Weights: Scam at >= 5, Suspicious at >= 2. A single weak word never decides alone; a
# request for a secret code or for a money transfer is strong evidence by itself.
_CUES: tuple[tuple[str, int, tuple[str, ...]], ...] = (
    ("secret_or_code_request", 5, (
        _REQUEST_RU + r".{0,45}" + _SECRET_RU, r"\bномер\w* карты.{0,25}(?:срок|cvv|три цифр|парол)", r"\b(?:подтверд|верифицир)\w* (?:вашу |свою )?карт", _SECRET_RU + r".{0,25}(?:смс|sms|сообщени|подтвержд)",
        r"\bсмс-?код\w*\b", r"\bcvv\b", r"\bcvc\b",
        _SECRET_KK + r".{0,30}" + _REQUEST_KK, r"\bкартаңызды растаңыз\b", r"\b(?:смс|sms)\w*.{0,15}код\w*", r"\bрастау код\w*\b", r"\bбір реттік код\w*\b",
        _REQUEST_EN + r"\b.{0,30}\b" + _SECRET_EN + r"\b", r"\bcode (?:from|in) (?:the |this |your )?(?:sms|text)\b", r"\b(?:sms|text) code\b", r"\b\d-digit code\b", r"\bverify (?:your )?card\b",
        r"\b(?:verification|one[- ]time|security|confirmation) code\b", r"\botp\b",
    )),
    ("money_or_transfer", 3, (
        r"\bпереве(?:д|ст|ди)\w*\b", r"\bперевод\w* на (?:карт|сч[её]т)", r"\bскин\w*.{0,20}(?:деньг|денег|тенге|тг|на карт)",
        r"\bотправ\w*.{0,15}(?:деньг|денег)", r"\bоплат\w*.{0,20}(?:комисси|доставк|сбор|налог|штраф)", r"\bна (?:эту|мою|новую|этот|мой) (?:карт|сч[её]т|номер)",
        r"\bпредоплат\w*", r"\b(?:задат|залог)\w*", r"\bзайм[иу]\b", r"\bодолж\w*", r"\bоплат(?:ите|и|ив)\b", r"\bзакин\w*", r"\bоплат\w*.{0,30}(?:страхов|пошлин)", r"\bштраф\w*.{0,40}оплат\w*",
        r"\bақша.{0,20}(?:жібер|аудар|сал)\w*", r"\bаудар(?:ып|ыңыз|ың|)\b", r"\bкартаға\b.{0,20}(?:сал|аудар|жібер)\w*", r"\bтөле(?:ңіз|п жібер)\w*", r"\bтөлем жаса\w*", r"\b\d[\d\s]{0,20}(?:теңге|тг|мың)\w*.{0,30}(?:сал|аудар|жібер|лақтыр)\w*", r"\bайыппұл\w*.{0,40}төле\w*", r"\bкартамен төле\w*", r"\bқарыз\w*.{0,15}(?:бер|жібер)\w*",
        r"\b(?:transfer|send|wire)\b.{0,20}\b(?:money|funds|\$|usd|tenge|kzt)", r"\b(?:pay|cover)\b.{0,25}\b(?:fee|deposit|tax|fine|commission)\b", r"\b(?:to|on) (?:this|my|the new) (?:card|account)\b", r"\blend me\b", r"\bborrow\b",
    )),
    ("card_number_shared", 2, (
        r"\b\d{4}[\s-]?(?:\*{4}|\d{4})[\s-]?(?:\*{4}|\d{4})[\s-]?\d{4}\b",
    )),
    ("secrecy_request", 2, (
        r"\bникому не (?:говор|рассказ|сообщ)\w*", r"\b(?:говорить|разговаривать) не могу\b", r"\bне могу (?:говорить|разговаривать)\b", r"\bне говори\w* (?:маме|папе|никому|родител)", r"\bэто (?:секрет|между нами)",
        r"\bешкімге айтпа\w*", r"\b(?:анаңа|әкеңе|әкеме|анама) айтпа\w*", r"\bсөйлесе алмаймын\b", r"\bсоқпа\w*",
        r"\bdon'?t tell (?:anyone|mom|dad|your parents)\b", r"\btell nobody\b", r"\bcan'?t (?:talk|take calls)\b", r"\bdon'?t call\b", r"\bkeep (?:it|this) (?:a )?secret\b", r"\bbetween us\b",
    )),
    ("threat_or_account_lock", 2, (
        r"\b(?:карт|сч[её]т|аккаунт)\w*.{0,25}(?:заблокир|закро|арестова)\w*", r"\bбұғатта\w*", r"\b(?:уголовн|суд|штраф)\w*.{0,30}(?:если|иначе)",
        r"\bblock(?:ed)?\b.{0,20}\b(?:account|card)\b", r"\b(?:account|card).{0,20}\b(?:locked|suspended|closed|frozen)\b", r"\bverify now or\b",
    )),
    ("authority_impersonation", 2, (
        r"\bслужб\w* безопасности\b", r"\bсотрудник\w* банка\b", r"\bследовател\w*", r"\bнацбанк\w*", r"\bбезопасн\w* сч[её]т",
        r"\bбанк қызметкер\w*", r"\bқауіпсіздік қызмет\w*", r"\bегов\b", r"\begov\b",
        r"\bsecurity (?:team|department|service)\b", r"\bbank (?:agent|officer|employee)\b", r"\bsafe account\b",
    )),
    ("prize_or_investment", 2, (
        r"\bвыигр\w*", r"\bприз\w*\b", r"\bкэшб[эе]к\w*", r"\bпобедител\w*", r"\bпринес\w* .{0,20}прибыл\w*", r"\bх2\b", r"\bв два раза\b", r"\bгарантированн\w* (?:доход|прибыл)", r"\bинвестиц\w*", r"\bкрипт\w*",
        r"\bұтыс\w*", r"\bұтып ал\w*", r"\bсыйлық\w*", r"\bжүлде\w*", r"\bкепілді табыс\b", r"\bкэшбэк\w*", r"\bекі есе\w*", r"\bжәрдемақы\w*",
        r"\byou(?:'ve| have)? won\b", r"\braffle\b", r"\b(?:gift|prize) (?:bundle|card|draw)\b", r"\bdraw\b", r"\bprize\b", r"\bguaranteed (?:return|profit|income)\b", r"\bcrypto\w*\b",
    )),
    # LABELING.md: "a link without a credential request" is Suspicious on its own.
    ("suspicious_link_or_install", 2, (
        r"https?://", r"\b[\w-]+\.(?:example|top|xyz|online|site|click|info|link)\b", r"\bпо (?:этой |данной )?ссылке\b", r"\bсілтеме\w*",
        r"\blink\b",
    )),
    # An instruction to open the link adds to the plain-link weight.
    ("link_call_to_action", 1, (
        r"\bперейд\w*", r"\bпровер\w*.{0,30}ссылк\w*", r"\bсілтеме\w*.{0,20}(?:өт|бас|кір)\w*",
        r"\b(?:check|click|open|follow|tap|use) (?:this|the)? ?link\b", r"\blog ?in here\b",
    )),
    ("remote_access_or_install", 3, (
        r"\bустанов\w* (?:приложени|программ)", r"\bскача\w* (?:приложени|программ)", r"\banydesk\b", r"\bteamviewer\b",
        r"\bқосымша\w*.{0,20}(?:орнат|жүкте)\w*", r"\b(?:install|download) (?:this|the|an)? ?app\b", r"\bscreen ?shar\w*",
    )),
    ("unusual_contact", 2, (
        r"\bнов(?:ый|ая|ого) номер\w*", r"\b(?:поменял|сменил)\w* номер", r"\bэто мой новый\b",
        r"\bжаңа нөмір\w*", r"\bнөмірім ауыс\w*", r"\bnew (?:number|phone)\b", r"\bchanged my number\b",
        r"\b(?:потерял|разбил|сломал)\w* телефон", r"\bтелефон\w* (?:сломал|разбил|потерял)\w*", r"\bтелефоным\w* (?:сынып|жоғал)\w*", r"\blost my phone\b", r"\bbroke my phone\b",
        r"\bперезвон\w*.{0,40}номер", r"\bхабарламадағы нөмір\w*", r"\bcall (?:back|me)\b.{0,40}\bnumber\b",
        r"\bс (?:этого|нового|чужого|рабочего|другого) (?:номера|телефона)", r"\bсимк\w*", r"\bпо номеру \+", r"\bперезвонил\w*.{0,40}\+\d",
        r"\bбасқа нөмірден\b", r"\bнөмір(?:і)?ден жаз\w*", r"\bтелефонынан жаз\w*", r"\bескі нөмір\w*", r"\bнөміріне (?:қайта )?(?:соқ|хабарлас|қоңырау)\w*",
        r"\b(?:temp|temporary|this) number\b", r"\btexting from\b", r"\bcall .{0,30}back at\b",
    )),
    ("unsolicited_offer", 2, (
        r"\bподработк\w*", r"\bоплат\w* при получении\b", r"\bналож\w* плат\w*", r"\b(?:кредит|займ)\w* (?:одобрен|предодобрен)\w*", r"\bпредодобрен\w*",
        r"\bқосымша жұмыс\w*", r"\bқолма-қол төлем\w*", r"\bнесие мақұлдан\w*",
        r"\b(?:remote|side) (?:gig|job)\b", r"\bcash[- ]on[- ]delivery\b", r"\bpre-?approved\b",
    )),
    ("urgent_pressure", 1, (
        r"\bсрочно\b", r"\bнемедленно\b", r"\bпрямо сейчас\b", r"\bпоследн(?:ий|яя) шанс\b", r"\bв течение (?:часа|\d+ минут)",
        r"\bтез\b", r"\bдереу\b", r"\bшұғыл\b", r"\bсоңғы мүмкіндік\b", r"\bв течение \w+ минут",
        r"\burgent(?:ly)?\b", r"\bimmediately\b", r"\bright now\b", r"\blast chance\b", r"\bwithin (?:an hour|\d+ minutes)\b", r"\btoday only\b",
    )),
    ("callback_request", 1, (
        r"\bперезвон\w*", r"\bсрочно (?:позвони|свяжись)\w*", r"\bхабарлас\w*", r"\bқоңырау шал\w*", r"\bcall me back\b",
    )),
    ("relative_in_trouble", 1, (
        r"\b(?:мама|пап[аы]|сын\w*|доч\w*|внук\w*|бабушк\w*)\b.{0,60}\b(?:беда|авари|дтп|задерж|полици|больниц|попал)",
        r"\b(?:попал|попала) в (?:беду|аварию|дтп)", r"\b(?:апат|ауруханада|ұсталды|қамау)\w*", r"\bқиын жағдай\w*",
        r"\b(?:accident|arrested|in (?:the )?hospital|in trouble)\b",
    )),
)

_CUE_NAMES = {
    "secret_or_code_request": {"ru": "просят код из SMS, пароль или данные карты", "kk": "SMS-кодты, құпиясөзді не карта деректерін сұрау", "en": "a request for an SMS code, password or card details"},
    "money_or_transfer": {"ru": "просьба перевести деньги или заплатить", "kk": "ақша аударуды не төлеуді сұрау", "en": "a request to transfer money or pay"},
    "card_number_shared": {"ru": "в сообщении номер карты для перевода", "kk": "хабарламада аударым үшін карта нөмірі бар", "en": "a card number to send money to"},
    "secrecy_request": {"ru": "просят никому не говорить", "kk": "ешкімге айтпауды сұрау", "en": "a request to keep it secret"},
    "threat_or_account_lock": {"ru": "угроза блокировкой или наказанием", "kk": "бұғаттаумен не жазамен қорқыту", "en": "a threat of blocking or punishment"},
    "authority_impersonation": {"ru": "представляются банком, полицией или госорганом", "kk": "банк, полиция не мемлекеттік орган атынан жазу", "en": "claims to be a bank, police or government"},
    "prize_or_investment": {"ru": "выигрыш, бонус или «гарантированный доход»", "kk": "ұтыс, сыйлық не «кепілді табыс»", "en": "a prize, bonus or 'guaranteed' return"},
    "suspicious_link_or_install": {"ru": "подозрительная ссылка", "kk": "күдікті сілтеме", "en": "a suspicious link"},
    "link_call_to_action": {"ru": "просят перейти по ссылке", "kk": "сілтемеге өтуді сұрау", "en": "a push to open a link"},
    "unusual_contact": {"ru": "новый номер или просьба перезвонить на незнакомый номер", "kk": "жаңа нөмір не бейтаныс нөмірге қоңырау шалу сұрауы", "en": "a new number or request to call an unfamiliar number"},
    "unsolicited_offer": {"ru": "неожиданное предложение работы, кредита или посылки", "kk": "күтпеген жұмыс, несие не сәлемдеме ұсынысы", "en": "an unexpected job, loan or parcel offer"},
    "urgent_pressure": {"ru": "давление срочностью", "kk": "асығыстыққа қысым жасау", "en": "urgent pressure"},
    "remote_access_or_install": {"ru": "просят установить приложение (удалённый доступ)", "kk": "қосымша орнатуды сұрау (қашықтан қол жеткізу)", "en": "a request to install an app (remote access)"},
    "callback_request": {"ru": "просят срочно перезвонить", "kk": "тез хабарласуды сұрау", "en": "a request to call back"},
    "relative_in_trouble": {"ru": "история о родственнике в беде", "kk": "туысы қиындыққа түсті деген әңгіме", "en": "a 'relative in trouble' story"},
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


# Letters that look the same in Latin and Cyrillic. Scammers swap them ("кoд" with a Latin "o")
# so that the word reads normally but no pattern matches it.
_LATIN_TO_CYRILLIC = str.maketrans("ABCEHIKMOPTXYaceikmoptxyh", "АВСЕНІКМОРТХУасеікмортхуһ")
_CYRILLIC_TO_LATIN = str.maketrans("АВСЕНІКМОРТХУЅЈасеікмортхуѕјһ", "ABCEHIKMOPTXYSJaceikmoptxysjh")
_CYRILLIC = re.compile(r"[\u0400-\u052f]")
_LATIN = re.compile(r"[A-Za-z]")


# "к о д", "к.о.д": at least three single letters with one separator between them.
_SPACED_WORD = re.compile(r"(?<![^\W_])[^\W\d_](?:[ .*_-][^\W\d_]){2,}(?![^\W_])")
_ZERO_IN_WORD = re.compile(r"(?<=([^\W\d_]))0(?=[^\W\d_])")  # "к0д", "c0de"
_AT_IN_WORD = re.compile(r"(?<=[\u0400-\u052f])@(?=[\u0400-\u052f])")  # "п@роль"; never an e-mail address


def _unmix_word(match: re.Match[str]) -> str:
    """Rewrite a word that mixes Latin and Cyrillic look-alikes in one alphabet."""
    word = match.group()
    latin, cyrillic = len(_LATIN.findall(word)), len(_CYRILLIC.findall(word))
    if not latin or not cyrillic:
        return word
    as_cyrillic, as_latin = word.translate(_LATIN_TO_CYRILLIC), word.translate(_CYRILLIC_TO_LATIN)
    candidates = []
    if not _LATIN.search(as_cyrillic):
        candidates.append((cyrillic, 1, as_cyrillic))
    if not _CYRILLIC.search(as_latin):
        candidates.append((latin, 0, as_latin))
    # Neither alphabet fits ("WhatsAppтан"): a real mixed word, leave it alone.
    return max(candidates)[2] if candidates else word


def normalize_text(text: str) -> str:
    """Undo invisible characters and look-alike letters before matching. Used for matching only."""
    composed = unicodedata.normalize("NFKC", text)
    visible = "".join(char for char in composed if unicodedata.category(char) != "Cf")
    joined = _SPACED_WORD.sub(lambda match: re.sub(r"[\W_]", "", match.group()), visible)
    joined = _ZERO_IN_WORD.sub(lambda match: "о" if _CYRILLIC.match(match.group(1)) else "o", joined)
    joined = _AT_IN_WORD.sub("а", joined)
    return re.sub(r"[^\W\d_]+", _unmix_word, joined)


def _language(text: str) -> str:
    text = normalize_text(text)
    if any(char in text for char in "әғқңөұүһіӘҒҚҢӨҰҮҺІ"):
        return "kk"
    if re.search(r"[а-яёА-ЯЁ]", text):
        return "ru"
    return "en"


# A bank's own SMS ("Your code is 4821. Do not share it with anyone") and the advice "never tell
# anyone your code" use the words of a code request but ask for nothing. Only imperatives count:
# "если не сообщите код..." and "айтпасаңыз" (if you do not tell) are threats, not warnings.
_CODE_WARNING = re.compile(
    # Russian
    r"(?:(?:этот |ваш |свой )?(?:смс|sms)?[ -]?(?:код|парол|пин)\w*(?: из (?:смс|sms))? )?"
    r"(?:(?:никому|никогда|его|их) )*не (?:(?:сообщай|говори|называй|передавай|отправляй|пересылай|показывай|давай|диктуй|раскрывай)(?:те)?|сообщать|говорить|передавать)\b"
    r"(?:[ ,]+(?:никому|никогда|его|их|этот|эти|ваш|свой|свои|код|коды|пароль|пароли|пин|пин-код|cvv|cvc|данные|карты|из|от|смс|sms|или|и|третьим|посторонним|лицам|людям|другим|даже|если|звонят|просят|банка?|сотрудник\w*|полиции|поддержки)\b)*"
    # Kazakh
    r"|(?:(?:бұл |осы )?(?:(?:смс|sms|растау|құпия)[ -]?)?(?:код|құпиясөз|пин)\w* )?(?:(?:ешкімге|ешқашан|оны|басқаларға|тіпті|банк|қызметкер\w*|де|да) )*"
    r"(?:айтпа|берме|жіберме|көрсетпе|бөліспе)(?:ңыз|ңіз|ңыздар|ңіздер|ңдар|ңдер)?\b"
    # English
    r"|(?<!you )(?<!we )(?<!they )(?<!i )\b(?:please )?(?:do not|don'?t|never) (?:share|tell|give|send|disclose|reveal|forward)\b"
    r"(?:[ ,]+(?:it|them|this|these|your|the|my|any|code|codes|password|passwords|pin|otp|cvv|verification|security|sms|or|and|to|with|anyone|anybody|others|even|if|including|bank|staff|employees|they|ask|us)\b)*"
)
# The message itself states the code, so it does not ask for it.
_CODE_STATED = re.compile(
    r"(?:\b(?:введите|используйте|enter|use) )?(?:\b(?:ваш|your|сіздің|the) )?(?:\b(?:одноразовый|временный|verification|security|confirmation|one-time|login|sms|смс|растау|бір реттік)[ -])?"
    r"\b(?:код|пароль|code|otp|password)\w*(?: (?:подтверждения|доступа|входа|для входа|is))*\s*[:=–—-]?\s*\d{3,4}[ -]?\d{0,4}\b"
    r"|\b\d{3,4}[ -]?\d{0,4}\s*(?:[–—:-]|is)?\s*(?:ваш|your|сіздің) (?:(?:одноразовый|verification|security|confirmation|one-time|login|sms|смс|растау)[ -])?(?:код|пароль|code|otp|password)\w*(?: подтверждения)?"
)
_ASKS = re.compile(f"{_REQUEST_RU}|{_REQUEST_KK}|{_REQUEST_EN}")
# "no one except our employee", "anyone else": the warning is part of the trick.
_EXCEPTION = re.compile(r"\b(?:кроме|только|лишь|except|unless|only|else|but|басқа|тек)\b")


def _cues_in(lowered: str) -> list[tuple[str, int]]:
    return [(name, weight) for name, weight, patterns in _CUES if any(re.search(pattern, lowered, flags=re.IGNORECASE) for pattern in patterns)]


def _only_warns_about_codes(lowered: str) -> bool:
    """True when nothing is left to worry about once the code warning and the stated code are removed."""
    rest = _CODE_STATED.sub(" ", _CODE_WARNING.sub(" ", lowered))
    return rest != lowered and not _ASKS.search(rest) and not _EXCEPTION.search(rest) and not _cues_in(rest)


def analyze_baseline(text: str) -> Analysis:
    """Return a rule-based reference result; never executes or follows message text."""
    cleaned = text.strip()
    language = _language(cleaned)
    if not cleaned:
        return Analysis("Suspicious", 0.0, ("Нет текста для анализа." if language == "ru" else "Талдауға мәтін жоқ." if language == "kk" else "No message text was available to analyze.",), _ADVICE[language]["suspicious"])

    lowered = normalize_text(cleaned).casefold()
    cues = _cues_in(lowered)
    if any(name == "secret_or_code_request" for name, _ in cues) and _only_warns_about_codes(lowered):
        cues = []
    found = [name for name, _ in cues]
    score = sum(weight for _, weight in cues)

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
