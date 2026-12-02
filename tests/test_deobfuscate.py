"""Masked contacts must be found BEFORE anything is stored (ru, kk and mixed text)."""

import pytest

from radar.ingest.anonymizer import Anonymizer
from radar.ingest.deobfuscate import reveal_contacts

SALT = "test-salt-0123456789abcdef"
ZWSP = "​"


@pytest.fixture
def anon():
    return Anonymizer(SALT)


def entities(anon, text):
    return anon.anonymize(text).entities


def same_as(anon, masked, plain):
    """The masked text must produce exactly the same entities as the plain one."""
    got = entities(anon, masked)
    assert got, f"nothing found in {masked!r}"
    assert got == entities(anon, plain)


# ---------------------------------------------------------------- handles

@pytest.mark.parametrize("masked", [
    "Пиши @ ivan_work сейчас",
    "Пиши @   ivan_work сейчас",
    "Пиши @ ivan_work сейчас",
    "Пиши ＠ivan_work сейчас",                  # fullwidth @
    f"Пиши @iv{ZWSP}an_work сейчас",             # zero-width space inside
    "Пиши @іvаn_wоrk сейчас",                    # Cyrillic і, а, о inside a Latin handle
])
def test_masked_handle_ru(anon, masked):
    same_as(anon, masked, "Пиши @ivan_work сейчас")


def test_masked_handle_kk(anon):
    same_as(anon, "Тек Telegram арқылы жазыңыз: @ aibek_job", "Тек Telegram арқылы: @aibek_job")


def test_masked_handle_mixed(anon):
    same_as(anon, "Жұмыс бар, пиши @ іvаn_wоrk срочно", "Жұмыс бар, пиши @ivan_work срочно")


def test_cyrillic_word_after_at_is_not_a_handle(anon):
    assert entities(anon, "Всем привет @всем, работа есть") == []


@pytest.mark.parametrize("masked", [
    "t . me / ivan_work", "t me/ivan_work", "t.me /ivan_work", "T . ME / Ivan_Work",
    "telegram . me / ivan_work", "t нүкте me / ivan_work", "t (dot) me/ivan_work",
])
def test_masked_tme_link(anon, masked):
    same_as(anon, f"Пиши сюда {masked}", "Пиши сюда @ivan_work")


def test_masked_email_and_domain(anon):
    same_as(anon, "ivan (at) mail (dot) ru", "ivan@mail.ru")
    same_as(anon, "ivan собака mail.ru", "ivan@mail.ru")
    same_as(anon, "Сайт: example . kz", "Сайт: example.kz")


# ---------------------------------------------------------------- phones

@pytest.mark.parametrize("masked", [
    "8.701.123.45.67", "8/701/123/45/67", "8_701_123_45_67", "+7.701.123.45.67",
    "８７０１１２３４５６７",                            # fullwidth digits
    "𝟖𝟕𝟎𝟏𝟏𝟐𝟑𝟒𝟓𝟔𝟕",                                  # math bold digits
    "8️⃣7️⃣0️⃣1️⃣1️⃣2️⃣3️⃣4️⃣5️⃣6️⃣7️⃣",              # keycap emoji
    "8 701 123 45 67",
])
def test_masked_phone_formats(anon, masked):
    same_as(anon, f"Звони {masked}", "Звони 87011234567")


def test_phone_spelled_in_russian_words(anon):
    same_as(anon, "Звони восемь семь ноль один один два три четыре пять шесть семь сразу",
            "Звони 87011234567 сразу")


def test_phone_spelled_in_russian_words_with_plus(anon):
    same_as(anon, "Звони плюс семь семь ноль ноль один два три четыре пять шесть семь",
            "Звони +77001234567")


def test_phone_spelled_in_kazakh_words(anon):
    same_as(anon, "Жазыңыз: сегіз жеті нөл бір бір екі үш төрт бес алты жеті",
            "Жазыңыз: 87011234567")


def test_phone_mixed_words_and_digits(anon):
    same_as(anon, "Пиши мне: 8 семь ноль 1 123 четыре пять 67", "Пиши мне: 87011234567")


def test_card_with_dots(anon):
    same_as(anon, "Карта 4400.4301.2345.6789", "Карта 4400 4301 2345 6789")


# ---------------------------------------------------------------- no false alarms

@pytest.mark.parametrize("text", [
    "Бір екі үш — оқыңыз",                  # a few digit words in ordinary Kazakh text
    "У нас два офиса и три склада",
    "Даты: 12.12.2026, 13.12.2026 и 14.12.2026",
    "Зарплата 100 000-300 000 тг",
    "Kaspi 24/7, работа 5/2",
])
def test_ordinary_text_is_untouched(anon, text):
    assert entities(anon, text) == []
    assert reveal_contacts(text).split() == text.split()


def test_emoji_and_kazakh_letters_survive(anon):
    text = "Жұмыс бар 💰 ә ғ қ ң ө ұ ү һ і 👨‍👩‍👧"
    assert anon.anonymize(text).text == text
