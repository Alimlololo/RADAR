"""Reveal masked contacts so the anonymizer can find and hide them.

Recruiters hide contacts from filters:
    "@ ivan_work"            -> "@ivan_work"
    "t . me / ivan_work"     -> "t.me/ivan_work"
    "@іvаn_wоrk"             -> "@ivan_work"   (Cyrillic і, а, о look like Latin i, a, o)
    "8.701.123.45.67"        -> "8 701 123 45 67"
    "восемь семь ноль один…" -> "8701…"
    "ivan (at) mail (dot) ru"-> "ivan@mail.ru"

This runs IN MEMORY, inside Anonymizer.anonymize(), right before the identifiers are replaced.
Its output is never stored: the next step turns every revealed contact into a placeholder.

Each rule is one small function, applied in the order listed in reveal_contacts().
"""

import re
import unicodedata

# ---------------------------------------------------------------- invisible characters

# Zero-width space, zero-width non-joiner, word joiner, BOM, soft hyphen.
# Inserted between letters of a word so that a filter does not see "ivan".
INVISIBLE_RE = re.compile("[​‌⁠﻿­]")
# Zero-width JOINER is also used inside emoji (family emoji), so it is removed only between
# letters/digits.
ZWJ_BETWEEN_ALNUM_RE = re.compile(r"(?<=\w)‍(?=\w)")
# Keycap emoji: "8️⃣" = "8" + VARIATION SELECTOR-16 + COMBINING ENCLOSING KEYCAP
KEYCAP_RE = re.compile("([0-9#*])️?⃣")


def remove_invisible(text: str) -> str:
    text = INVISIBLE_RE.sub("", text)
    text = ZWJ_BETWEEN_ALNUM_RE.sub("", text)
    return KEYCAP_RE.sub(r"\1", text)


# ---------------------------------------------------------------- unusual digits and symbols


def ascii_digits_and_symbols(text: str) -> str:
    """Fullwidth "＠８７０１", bold "𝟖𝟕𝟎", Arabic-Indic digits -> ordinary "@8701"."""
    out = []
    for ch in text:
        if ch.isascii():
            out.append(ch)
        elif ch.isdecimal():  # any Unicode decimal digit
            out.append(str(unicodedata.decimal(ch)))
        elif "！" <= ch <= "～":  # fullwidth ASCII block: ＠ ． ／ Ａ…
            out.append(chr(ord(ch) - 0xFEE0))
        else:
            out.append(ch)
    return "".join(out)


# ---------------------------------------------------------------- look-alike letters in handles

# Telegram usernames may contain ONLY Latin letters, digits and "_".
# So a Cyrillic letter inside "@…" can only be a disguise: map it to the Latin letter it imitates.
LOOKALIKE_MAP = {
    "а": "a", "е": "e", "о": "o", "р": "p", "с": "c", "у": "y", "х": "x", "к": "k",
    "і": "i", "ј": "j", "ѕ": "s", "һ": "h", "ԁ": "d", "ԛ": "q", "ԝ": "w", "ӏ": "l",
    "А": "A", "В": "B", "Е": "E", "К": "K", "М": "M", "Н": "H", "О": "O", "Р": "P",
    "С": "C", "Т": "T", "Х": "X", "У": "Y", "І": "I", "Ј": "J", "Ѕ": "S",
}
CYR_TO_LAT = str.maketrans(LOOKALIKE_MAP)
LOOKALIKES = "".join(LOOKALIKE_MAP)
# ---------------------------------------------------------------- spaced-out handles and links

AT_WORDS = r"(?:at|собака|собачка)"
DOT_WORDS = r"(?:dot|точка|нүкте)"

# "ivan (at) mail (dot) ru", "ivan [собака] mail.ru"
BRACKET_AT_RE = re.compile(r"\s*[(\[{]\s*" + AT_WORDS + r"\s*[)\]}]\s*", re.IGNORECASE)
BRACKET_DOT_RE = re.compile(r"\s*[(\[{]\s*" + DOT_WORDS + r"\s*[)\]}]\s*", re.IGNORECASE)
# "ivan собака mail.ru" (bare word between two Latin tokens)
BARE_AT_RE = re.compile(r"(?<=[A-Za-z0-9])\s+собака\s+(?=[A-Za-z0-9])", re.IGNORECASE)

# "ivan @ gmail.com" -> "ivan@gmail.com"
SPACED_EMAIL_RE = re.compile(r"([A-Za-z0-9._%+\-]+)\s+@\s*([A-Za-z0-9\-]+\.[A-Za-z]{2,})\b")

# "@ ivan_work" or "@  ivan" -> "@ivan_work" (only when a username-like word follows; the
# word may contain look-alike Cyrillic letters, they are fixed later)
SPACED_AT_RE = re.compile(r"@\s+(?=[A-Za-z0-9_" + LOOKALIKES + r"]{3,})")

# "t . me / ivan", "t me/ivan", "t.me /ivan", "telegram . me / ivan", "wa . me / 7701…"
SPACED_TME_RE = re.compile(
    r"\b(t|telegram|wa)\s*(?:[.,]|" + DOT_WORDS + r")?\s*me\s*/\s*(?=[A-Za-z0-9_+])",
    re.IGNORECASE,
)

# "example . kz", "bit (dot) ly" -> "example.kz"
TLDS = r"(?:com|kz|ru|org|net|me|io|ly|gl|info|biz|site|online|shop|pro|app|link|cc|to|su)"
SPACED_DOMAIN_RE = re.compile(
    r"\b([A-Za-z0-9\-]{2,})(?:\s+\.\s*|\s*\.\s+|\s+" + DOT_WORDS + r"\s+)(" + TLDS + r")\b",
    re.IGNORECASE,
)


def join_spaced_contacts(text: str) -> str:
    text = BRACKET_AT_RE.sub("@", text)
    text = BRACKET_DOT_RE.sub(".", text)
    text = BARE_AT_RE.sub("@", text)
    text = SPACED_EMAIL_RE.sub(lambda m: f"{m.group(1)}@{m.group(2)}", text)
    text = SPACED_AT_RE.sub("@", text)
    text = SPACED_TME_RE.sub(lambda m: m.group(1).lower() + ".me/", text)
    return SPACED_DOMAIN_RE.sub(lambda m: f"{m.group(1)}.{m.group(2)}", text)


MIXED_HANDLE_RE = re.compile(r"(@|(?:t|telegram)\.me/)([A-Za-z0-9_" + LOOKALIKES + r"]{3,32})",
                             re.IGNORECASE)


def _fix_handle(match: re.Match) -> str:
    prefix, name = match.group(1), match.group(2)
    # Only touch names that already contain a Latin letter or digit: "@всем" stays as it is,
    # "@іvаn" becomes "@ivan".
    if not re.search(r"[A-Za-z0-9]", name):
        return match.group(0)
    return prefix + name.translate(CYR_TO_LAT)


def fix_lookalike_handles(text: str) -> str:
    return MIXED_HANDLE_RE.sub(_fix_handle, text)


# ---------------------------------------------------------------- numbers with dots / slashes

# Phone shape 1-3-3-2-2 (8 701 123 45 67) separated by dots, slashes or underscores.
# Spaces and hyphens are already understood by the anonymizer; dots are NOT added there globally,
# because "12.12.2026, 13.12.2026" would then look like a 16-digit card number.
DOTTED_PHONE_RE = re.compile(
    r"(?<!\d)(\+?[78])[ ._/]*\(?(\d{3})\)?[ ._/]*(\d{3})[ ._/]*(\d{2})[ ._/]*(\d{2})(?!\d)"
)
DOTTED_CARD_RE = re.compile(r"(?<!\d)(\d{4})[._/](\d{4})[._/](\d{4})[._/](\d{4})(?!\d)")


def _spaced(match: re.Match) -> str:
    # A plain run of digits ("77011234567" inside wa.me/...) has no disguise: leave it as it is.
    if not re.search(r"[._/]", match.group(0)):
        return match.group(0)
    return " ".join(match.groups())


def undot_numbers(text: str) -> str:
    text = DOTTED_PHONE_RE.sub(_spaced, text)
    return DOTTED_CARD_RE.sub(lambda m: " ".join(m.groups()), text)


# ---------------------------------------------------------------- numbers written as words

DIGIT_WORDS = {
    # Russian
    "ноль": "0", "нуль": "0", "один": "1", "одна": "1", "два": "2", "две": "2", "три": "3",
    "четыре": "4", "пять": "5", "шесть": "6", "семь": "7", "восемь": "8", "девять": "9",
    # Kazakh
    "нөл": "0", "бір": "1", "екі": "2", "үш": "3", "төрт": "4", "бес": "5", "алты": "6",
    "жеті": "7", "сегіз": "8", "тоғыз": "9",
    # "плюс семь" -> "+7"
    "плюс": "+",
}
# A token is a digit word or a group of digits.
TOKEN = r"(?:" + "|".join(sorted(DIGIT_WORDS, key=len, reverse=True)) + r"|\d+)"
DIGIT_RUN_RE = re.compile(
    r"(?<![^\W\d_])" + TOKEN + r"(?:[\s,\-]+" + TOKEN + r")+(?![^\W\d_])", re.IGNORECASE
)
# A run is converted only if it spells at least this many digits AND uses at least one word.
# "бір екі" ("one two") in normal text is never touched; a 10+ digit sequence is a phone/card.
MIN_SPELLED_DIGITS = 10


def _spell_out(match: re.Match) -> str:
    tokens = re.split(r"[\s,\-]+", match.group(0))
    converted = "".join(DIGIT_WORDS.get(t.lower(), t) for t in tokens)
    n_digits = sum(ch.isdigit() for ch in converted)
    used_words = any(t.lower() in DIGIT_WORDS for t in tokens)
    if used_words and n_digits >= MIN_SPELLED_DIGITS:
        return converted
    return match.group(0)


def words_to_digits(text: str) -> str:
    return DIGIT_RUN_RE.sub(_spell_out, text)


# ---------------------------------------------------------------- all rules in order


def reveal_contacts(text: str) -> str:
    text = remove_invisible(text)
    text = ascii_digits_and_symbols(text)
    text = join_spaced_contacts(text)
    text = fix_lookalike_handles(text)
    text = words_to_digits(text)
    text = undot_numbers(text)
    return text
