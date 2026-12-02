"""Anonymizer: replaces personal identifiers with salted-hash placeholders.

Runs in memory BEFORE anything is written to disk.

    "Пиши @ivan_work или 8 701 123 45 67"
 -> "Пиши <HANDLE_3f9a01bc> или <PHONE_77d0e412>"

Why a salted hash and not just "<HANDLE>"?
  The same handle always gets the same placeholder, so the graph can still see that two
  posts share a contact. But without the secret salt nobody can recover the original
  (you cannot just hash every phone number and compare).

Order matters: emails contain "@", so they are replaced before handles; links can contain
digits, so they are replaced before phone/card numbers.

Command line:
    python -m radar.ingest.anonymizer "Пиши @ivan_work, карта 4400 4301 2345 6789"
"""

import hashlib
import hmac
import re
import sys
import unicodedata
from dataclasses import dataclass, field

from radar.ingest.deobfuscate import reveal_contacts

# Placeholder kinds that can appear in anonymized text.
KINDS = ("HANDLE", "BOT", "PHONE", "CARD", "LINK", "EMAIL", "NUM")

# 8 hex characters = 4 billion possible values, so two different entities almost never collide.
HASH_LENGTH = 8

# ---------------------------------------------------------------- regular expressions

EMAIL_RE = re.compile(r"[A-Za-z0-9._%+\-]+@[A-Za-z0-9\-]+(?:\.[A-Za-z0-9\-]+)*\.[A-Za-z]{2,}")

# t.me/name, telegram.me/name, t.me/+invite, t.me/joinchat/invite
TME_RE = re.compile(
    r"(?:https?://)?(?:www\.)?(?:t|telegram)\.me/(?P<invite>\+|joinchat/)?(?P<name>[A-Za-z0-9_\-]+)"
    r"(?:/\d+)?/?",
    re.IGNORECASE,
)

URL_RE = re.compile(r"(?:https?://|www\.)[^\s<>\"']+", re.IGNORECASE)

# Bare domains such as "wa.me/77011234567" or "bit.ly/abc". Limited to common TLDs so that
# ordinary words with a dot ("т.е.") are not touched.
BARE_DOMAIN_RE = re.compile(
    r"(?<![\w@.])[A-Za-z0-9\-]+(?:\.[A-Za-z0-9\-]+)*\."
    r"(?:com|kz|ru|org|net|me|io|info|biz|xyz|site|online|shop|pro|app|link|ly|gl|cc|to|su|uz|kg)"
    r"(?![A-Za-z0-9\-])(?:/[^\s<>\"']*)?",
    re.IGNORECASE,
)

# Telegram usernames: Latin letters, digits, underscore. Not preceded by a word character,
# so "e-mail@..." (already removed) or "abc@def" are not handles.
HANDLE_RE = re.compile(r"(?<![\w@.])@([A-Za-z0-9_]{3,32})\b")

# A run of at least 10 digits that may be separated by spaces, hyphens or brackets:
#   +7 701 123 45 67 | 8(701)123-45-67 | 4400 4301 2345 6789 | 8 7 0 1 1 2 3 4 5 6 7
#   (\s also covers the non-breaking space that Telegram often puts inside numbers)
DIGITS_RE = re.compile(r"(?<!\d)\+?\(?\d(?:[\s\-()]{0,2}\d){9,}(?!\d)")

# "100 000-300 000" is a salary range, not a phone. Two thousands-formatted numbers.
MONEY_PART_RE = re.compile(r"\d{1,3}(?:\s\d{3})+")

TRAILING_PUNCTUATION = ".,;:!?)»\"'"


# ---------------------------------------------------------------- result object


@dataclass
class AnonymizationResult:
    text: str
    # (kind, hash) of every replaced entity, in order of appearance. No raw values here.
    entities: list[tuple[str, str]] = field(default_factory=list)


# ---------------------------------------------------------------- anonymizer


class Anonymizer:
    def __init__(self, salt: str):
        if not salt:
            raise ValueError("A non-empty salt is required")
        self._salt = salt.encode("utf-8")

    # ---------- hashing

    def hash_value(self, namespace: str, value: str, length: int = HASH_LENGTH) -> str:
        """HMAC-SHA256 of `namespace:value` with the secret salt, cut to `length` hex chars."""
        message = f"{namespace}:{value}".encode()
        return hmac.new(self._salt, message, hashlib.sha256).hexdigest()[:length]

    def pseudonym(self, prefix: str, value: str) -> str:
        """Pseudonym for a source (channel/site name): e.g. SRC_9f2c41d0."""
        return f"{prefix}_{self.hash_value(prefix, value.strip().lower())}"

    def _placeholder(self, kind: str, normalized_value: str) -> str:
        return f"<{kind}_{self.hash_value(kind, normalized_value)}>"

    # ---------- one function per identifier type

    def _telegram_name(self, name: str) -> str:
        """@name and t.me/name point to the same account, so they get the same placeholder."""
        name = name.lower()
        kind = "BOT" if name.endswith("bot") else "HANDLE"
        return self._placeholder(kind, name)

    def _replace_tme(self, match: re.Match) -> str:
        if match.group("invite"):  # private invite link -> treat as a link
            return self._placeholder("LINK", "t.me/+" + match.group("name"))
        return self._telegram_name(match.group("name"))

    def _replace_url(self, match: re.Match) -> str:
        url = match.group(0)
        # A sentence can end right after a link: "пиши сюда https://x.kz." -> keep the dot.
        tail = ""
        while url and url[-1] in TRAILING_PUNCTUATION:
            tail = url[-1] + tail
            url = url[:-1]
        normalized = re.sub(r"^(?:https?://)?(?:www\.)?", "", url.lower()).rstrip("/")
        return self._placeholder("LINK", normalized) + tail

    def _replace_digits(self, match: re.Match) -> str:
        raw = match.group(0)
        parts = raw.split("-")
        if len(parts) == 2 and all(MONEY_PART_RE.fullmatch(p.strip()) for p in parts):
            return raw  # salary range like "100 000-300 000": keep, it is a useful signal

        digits = re.sub(r"\D", "", raw)
        n = len(digits)
        if n == 11 and digits[0] in "78":  # Kazakh/Russian phone: 8 701... or +7 701...
            return self._placeholder("PHONE", "7" + digits[1:])
        if n == 10 and digits[0] == "7":  # phone without country code: 701 123 45 67
            return self._placeholder("PHONE", "7" + digits)
        if raw.startswith("+") and 10 <= n <= 15:  # other international phone
            return self._placeholder("PHONE", digits)
        if 13 <= n <= 19:  # bank card
            return self._placeholder("CARD", digits)
        # Anything else that long (e.g. 12-digit ИИН, account numbers) is also hidden.
        return self._placeholder("NUM", digits)

    # ---------- main entry point

    def anonymize(self, text: str) -> AnonymizationResult:
        # NFC: "й" typed as "и" + combining breve becomes one character. Kazakh letters stay.
        text = unicodedata.normalize("NFC", text)
        # Undo disguises like "@ ivan", "t . me / ivan", "восемь семь ноль…" (still in memory).
        text = reveal_contacts(text)

        text = EMAIL_RE.sub(lambda m: self._placeholder("EMAIL", m.group(0).lower()), text)
        text = TME_RE.sub(self._replace_tme, text)
        text = URL_RE.sub(self._replace_url, text)
        text = BARE_DOMAIN_RE.sub(self._replace_url, text)
        text = HANDLE_RE.sub(lambda m: self._telegram_name(m.group(1)), text)
        text = DIGITS_RE.sub(self._replace_digits, text)

        # Entities are read back from the final text, so they are in order of appearance.
        return AnonymizationResult(text=text, entities=extract_placeholders(text))


PLACEHOLDER_RE = re.compile(r"<(" + "|".join(KINDS) + r")_([0-9a-f]{" + str(HASH_LENGTH) + r"})>")


def extract_placeholders(anonymized_text: str) -> list[tuple[str, str]]:
    """Read (kind, hash) pairs back from anonymized text. Used later to build the graph."""
    return PLACEHOLDER_RE.findall(anonymized_text)


if __name__ == "__main__":
    from radar.config import get_salt

    if len(sys.argv) < 2:
        print('usage: python -m radar.ingest.anonymizer "text to anonymize"')
        sys.exit(1)
    result = Anonymizer(get_salt()).anonymize(" ".join(sys.argv[1:]))
    sys.stdout.reconfigure(encoding="utf-8")
    print(result.text)
    print("entities:", result.entities)
