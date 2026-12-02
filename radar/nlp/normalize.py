"""Text normalizer: makes disguised words comparable before dedup and classification.

Input is text that is ALREADY anonymized (contacts are placeholders). Output is used in memory
only (duplicate detection, TF-IDF, rules); the database keeps `text_anonymized` as it is.

Steps:
  1. NFC (one canonical form of every letter). Kazakh letters ә ғ қ ң ө ұ ү һ і are never touched.
  2. Look-alike letters inside words: recruiters write "рабoта" with a LATIN "o" so that keyword
     filters miss it. A word that has Cyrillic letters and no "definite" Latin letters gets its
     Latin look-alikes replaced by Cyrillic ones ("рabота" -> "работа"). The opposite also holds:
     "Tеlegrаm" with Cyrillic е, а inside a Latin word becomes "Telegram".
  3. Digits as letters in a Cyrillic word: "раб0та" -> "работа", "3аработок" -> "заработок".
  4. Whitespace is collapsed. Emoji are kept as they are (they are useful signals).

Command line:
    python -m radar.nlp.normalize "Рabоta на кapте"
"""

import re
import sys
import unicodedata

# Latin letter -> Cyrillic letter that looks the same.
LATIN_TO_CYR = {
    "A": "А", "B": "В", "C": "С", "E": "Е", "H": "Н", "K": "К", "M": "М", "O": "О", "P": "Р",
    "T": "Т", "X": "Х", "Y": "У",
    "a": "а", "c": "с", "e": "е", "k": "к", "o": "о", "p": "р", "x": "х", "y": "у",
}
# Cyrillic -> Latin, the reverse direction (only for letters that look like a Latin letter).
CYR_TO_LATIN = {v: k for k, v in LATIN_TO_CYR.items()}
CYR_TO_LATIN.update({"і": "i", "І": "I"})

KAZAKH_LETTERS = set("әғқңөұүһіӘҒҚҢӨҰҮҺІ")

WORD_RE = re.compile(r"[^\W_]+", re.UNICODE)  # letters and digits, no underscore, no emoji


def _is_cyrillic(ch: str) -> bool:
    return "Ѐ" <= ch <= "ӿ"


def _is_latin(ch: str) -> bool:
    return ("A" <= ch <= "Z") or ("a" <= ch <= "z")


def _fix_latin_i(ch: str, word: str) -> str:
    """Latin i/I has two possible Cyrillic twins: Kazakh і or Russian и. Decide by the word."""
    kazakh = any(c in KAZAKH_LETTERS and c not in "іІ" for c in word)
    if ch == "i":
        return "і" if kazakh else "и"
    return "І" if kazakh else "И"


def fix_word(word: str) -> str:
    """Repair one word that mixes alphabets. Words of a single alphabet are returned unchanged."""
    cyr_sure = [c for c in word if _is_cyrillic(c) and c not in CYR_TO_LATIN]
    lat_sure = [c for c in word if _is_latin(c) and c not in LATIN_TO_CYR and c not in "iI"]

    if cyr_sure and not lat_sure:  # a Cyrillic word with Latin intruders
        out = []
        for i, c in enumerate(word):
            if c in LATIN_TO_CYR:
                out.append(LATIN_TO_CYR[c])
            elif c in "iI":
                out.append(_fix_latin_i(c, word))
            elif c in "03" and 0 < i < len(word) - 1 and _is_cyrillic(word[i - 1]):
                out.append("о" if c == "0" else "з")
            elif c == "3" and i == 0 and len(word) > 1 and _is_cyrillic(word[1]):
                out.append("з")  # "3аработок"
            else:
                out.append(c)
        return "".join(out)

    if lat_sure and not cyr_sure:  # a Latin word with Cyrillic intruders
        return "".join(CYR_TO_LATIN.get(c, c) for c in word)

    return word


def normalize(text: str) -> str:
    text = unicodedata.normalize("NFC", text)
    text = WORD_RE.sub(lambda m: fix_word(m.group(0)), text)
    return " ".join(text.split())


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    print(normalize(" ".join(sys.argv[1:])))
