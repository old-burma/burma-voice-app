"""Language-aware number and symbol normalization for the Zero ONNX runner.

English digit runs become English words before the Burmese verbalizer runs;
Burmese digit runs are left for ``my_numbers.verbalize``. This keeps both
Myanmar and English pronunciation correct in mixed text.
"""

from __future__ import annotations

import re

DIGIT_RUN = re.compile(r"[0-9၀-၉]+")
URL_RE = re.compile(r"https?://\S+|www\.\S+", re.IGNORECASE)
EMAIL_RE = re.compile(r"[\w.+-]+@[\w-]+\.[\w.-]+")
DIGIT_WORDS_EN = (
    "zero",
    "one",
    "two",
    "three",
    "four",
    "five",
    "six",
    "seven",
    "eight",
    "nine",
)
SYMBOLS_MY = {
    "%": " ရာခိုင်နှုန်း ",
    "&": " နှင့် ",
    "+": " အပေါင်း ",
    "=": " အညီ ",
    "@": " အက်တ် ",
    "$": " ဒေါ်လာ ",
    "€": " ယူရို ",
    "£": " ပေါင် ",
    "¥": " ယန်း ",
    "฿": " ဘတ် ",
    "°": " ဒီဂရီ ",
}

SYMBOLS_EN = {
    "%": " percent ",
    "&": " and ",
    "+": " plus ",
    "=": " equals ",
    "@": " at ",
    "$": " dollars ",
    "€": " euros ",
    "£": " pounds ",
    "¥": " yen ",
    "฿": " baht ",
    "°": " degrees ",
    "×": " times ",
    "÷": " divided by ",
    "№": " number ",
}


def _digit_value(char: str) -> int | None:
    if "0" <= char <= "9":
        return ord(char) - ord("0")
    if char in "၀၁၂၃၄၅၆၇၈၉":
        return "၀၁၂၃၄၅၆၇၈၉".index(char)
    return None


def _detect_language(text: str) -> str:
    myanmar = sum(1 for char in text if 0x1000 <= ord(char) <= 0x109F)
    latin = sum(1 for char in text if char.isascii() and char.isalpha())
    if myanmar and latin:
        smaller, larger = min(myanmar, latin), max(myanmar, latin)
        return "mixed" if smaller / larger >= 0.2 else ("my" if myanmar > latin else "en")
    if myanmar:
        return "my"
    if latin:
        return "en"
    return "neutral"


def _context_language(text: str, start: int, end: int) -> str:
    before = text[:start].rstrip()
    match = re.search(r"([A-Za-z]+|[\u1000-\u109F]+)$", before)
    if match:
        return "en" if match.group(1)[0].isascii() else "my"
    after = len(text) - len(text[end:].lstrip())
    match = re.match(r"([A-Za-z]+|[\u1000-\u109F]+)", text[after:])
    if match:
        return "en" if match.group(1)[0].isascii() else "my"
    return "my"


def _english_digits(token: str) -> str:
    return " ".join(DIGIT_WORDS_EN[_digit_value(char)] for char in token)


def _expand_numbers(text: str, lang: str) -> str:
    def replace(match: re.Match[str]) -> str:
        local = lang if lang in ("en", "my") else _context_language(
            text, match.start(), match.end()
        )
        if local == "en":
            return f" {_english_digits(match.group(0))} "
        return match.group(0)

    return DIGIT_RUN.sub(replace, text)


def normalize_for_tts(text: str) -> str:
    """Prepare mixed Burmese/English text before ``my_numbers.verbalize``."""
    lang = _detect_language(text)
    if lang == "en":
        text = URL_RE.sub(" link ", text)
        text = EMAIL_RE.sub(" email ", text)
        for symbol, spoken in SYMBOLS_EN.items():
            text = text.replace(symbol, spoken)
    else:
        text = URL_RE.sub(" လင့်ခ် ", text)
        text = EMAIL_RE.sub(" အီးမေးလ် ", text)
        for symbol, spoken in SYMBOLS_MY.items():
            text = text.replace(symbol, spoken)
    text = _expand_numbers(text, lang)
    text = re.sub(r"\s+([.,!?;:])", r"\1", text)
    return re.sub(r"\s+", " ", text).strip()


detect_language = _detect_language
