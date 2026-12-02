import unicodedata

import pytest

from radar.nlp.normalize import normalize

KAZAKH = "ә ғ қ ң ө ұ ү һ і Ә Ғ Қ Ң Ө Ұ Ү Һ І"


def test_kazakh_letters_are_not_touched():
    assert normalize(KAZAKH) == KAZAKH
    assert normalize("Жұмыс бар, күніне 30 000 тг табыс") == "Жұмыс бар, күніне 30 000 тг табыс"


def test_nfc():
    decomposed = unicodedata.normalize("NFD", "Подработка й")
    assert decomposed != "Подработка й"
    assert normalize(decomposed) == "Подработка й"


@pytest.mark.parametrize("disguised, clean", [
    ("рaбoтa", "работа"),           # Latin a, o inside a Russian word
    ("кapтa", "карта"),
    ("пepeвoд", "перевод"),
    ("прiвет", "привет"),           # Latin i in a Russian word -> и
    ("раб0та", "работа"),           # zero as "о"
    ("3аработок", "заработок"),     # three as "з"
    ("ТЕХ", "ТЕХ"),                 # pure Latin acronym stays
])
def test_latin_lookalikes_in_cyrillic_words(disguised, clean):
    assert normalize(disguised) == clean


def test_latin_i_in_kazakh_word_becomes_kazakh_i():
    assert normalize("күнiне") == "күніне"
    assert normalize("жұмыс жaз") == "жұмыс жаз"


def test_cyrillic_lookalikes_in_latin_words():
    assert normalize("Tеlеgrаm") == "Telegram"       # Cyrillic е, а
    assert normalize("WhаtsApp") == "WhatsApp"


def test_mixed_sentence_and_emoji_are_kept():
    assert normalize("Рaбoтa 💰 тoлькo   нa Telegram 🔥") == "Работа 💰 только на Telegram 🔥"


def test_pure_words_and_numbers_unchanged():
    assert normalize("Kaspi Gold 24/7, 100 000 тг, 5/2") == "Kaspi Gold 24/7, 100 000 тг, 5/2"
    assert normalize("карта 4000") == "карта 4000"


def test_placeholders_survive():
    text = "Пиши <HANDLE_3f9a01bc> или <PHONE_77d0e412>"
    assert normalize(text) == text


def test_mixed_ru_kk():
    assert normalize("Жұмыс бар, рaбoтa есть") == "Жұмыс бар, работа есть"
