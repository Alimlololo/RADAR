"""Language identification: ru / kk / mixed.

A deliberately simple, explainable rule (no ML):
  - Kazakh evidence = words containing Kazakh-only letters (ә ғ қ ң ө ұ ү һ і)
                      + common Kazakh function words.
  - Russian evidence = common Russian function words.
  - If both kinds of evidence are substantial -> "mixed"; otherwise the one that dominates.

Why not a library? Most language-ID libraries are weak on short Kazakh texts and on
Russian-Kazakh code-switching, and a judge can read this rule in one minute.
Its accuracy is measured later against annotator labels (Phase 2).

Command line:
    python -m radar.nlp.langid "Жұмыс бар, күніне 20 000 тг"
"""

import re
import sys

KAZAKH_LETTERS = set("әғқңөұүһіӘҒҚҢӨҰҮҺІ")

KAZAKH_WORDS = {
    "және", "мен", "сен", "сіз", "сіздер", "біз", "олар", "бұл", "осы", "сол", "бар", "жоқ",
    "керек", "үшін", "бір", "екі", "ғана", "да", "де", "та", "те", "ма", "ме", "па", "пе",
    "жұмыс", "ақша", "табыс", "күн", "күніне", "жаз", "жазыңыз", "хабарлас", "тек", "қазір",
    "жылдам", "оңай", "үйден", "жас", "қала", "иә", "жоқпа", "болады", "береміз", "аласыз",
}

RUSSIAN_WORDS = {
    "и", "в", "во", "не", "на", "что", "с", "со", "по", "для", "это", "ты", "вы", "мы", "он",
    "она", "они", "как", "но", "или", "же", "от", "до", "за", "из", "у", "к", "о", "если",
    "нужно", "нужна", "нужен", "надо", "работа", "работу", "подработка", "деньги", "день",
    "пиши", "пишите", "только", "без", "опыта", "быстро", "есть", "нет", "все", "всё", "всем",
    "кто", "где", "когда", "завтра", "сегодня", "очень", "можно", "будет", "требуется",
    "требуются", "зарплата", "оплата",
}

WORD_RE = re.compile(r"[^\W\d_]+", re.UNICODE)

# If the weaker language has at least this share of the evidence, the text is "mixed".
MIXED_SHARE = 0.25


def detect_language(text: str) -> str:
    words = [w.lower() for w in WORD_RE.findall(text)]
    kk = 0
    ru = 0
    for w in words:
        if w in KAZAKH_WORDS or any(ch in KAZAKH_LETTERS for ch in w):
            kk += 1
        elif w in RUSSIAN_WORDS:
            ru += 1

    if kk == 0:
        return "ru"  # default: the large majority of our sources are Russian
    if ru == 0:
        return "kk"
    if min(kk, ru) / (kk + ru) >= MIXED_SHARE:
        return "mixed"
    return "kk" if kk > ru else "ru"


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    print(detect_language(" ".join(sys.argv[1:])))
