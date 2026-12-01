"""Tests for the anonymizer: handles, bots, phones, cards, links, emails in ru / kk / mixed text."""

import re

import pytest

from radar.ingest.anonymizer import Anonymizer, extract_placeholders

SALT = "test-salt-0123456789abcdef"


@pytest.fixture
def anon():
    return Anonymizer(SALT)


def kinds(result):
    return [kind for kind, _ in result.entities]


# ---------------------------------------------------------------- handles and bots


def test_handle_russian(anon):
    r = anon.anonymize("Подработка, пиши @ivan_work прямо сейчас")
    assert "@ivan_work" not in r.text
    assert re.search(r"пиши <HANDLE_[0-9a-f]{8}> прямо сейчас", r.text)
    assert kinds(r) == ["HANDLE"]


def test_bot_kazakh(anon):
    r = anon.anonymize("Тек бот арқылы жазыңыз: @EasyMoneyKZ_bot, жылдам табыс")
    assert "EasyMoney" not in r.text
    assert kinds(r) == ["BOT"]
    # Kazakh letters must survive untouched
    assert "арқылы жазыңыз" in r.text and "жылдам табыс" in r.text


def test_handle_and_tme_link_get_same_placeholder(anon):
    """@name and t.me/name are the same account: graph links must survive anonymization."""
    a = anon.anonymize("пиши @Ivan_Work")
    b = anon.anonymize("пиши https://t.me/ivan_work")
    c = anon.anonymize("t.me/ivan_work/123 посмотри пост")
    assert a.entities == b.entities == c.entities
    assert a.entities[0][0] == "HANDLE"


def test_tme_invite_link_is_a_link(anon):
    r = anon.anonymize("Закрытый чат: https://t.me/+AbCdEf123_xyz")
    assert kinds(r) == ["LINK"]
    assert "AbCdEf" not in r.text


# ---------------------------------------------------------------- phones


@pytest.mark.parametrize(
    "phone",
    ["+7 701 123 45 67", "87011234567", "8 (701) 123-45-67", "+77011234567", "701 123 45 67",
     "8 7 0 1 1 2 3 4 5 6 7", "8 701 123 45 67"],
)
def test_phone_formats_are_all_the_same_entity(anon, phone):
    reference = anon.anonymize("тел +7 701 123 45 67").entities
    r = anon.anonymize(f"тел {phone}")
    assert r.entities == reference
    assert r.entities[0][0] == "PHONE"
    assert not re.search(r"\d{3}", r.text.replace(r.entities[0][1], ""))


def test_phone_in_kazakh_text(anon):
    r = anon.anonymize("Хабарласыңыз: 8 777 555 44 33, тек WhatsApp")
    assert kinds(r) == ["PHONE"]
    assert "777" not in r.text
    assert "Хабарласыңыз:" in r.text


def test_phone_glued_to_cyrillic_word(anon):
    r = anon.anonymize("тел87011234567")
    assert "87011234567" not in r.text
    assert kinds(r) == ["PHONE"]


# ---------------------------------------------------------------- cards and long numbers


@pytest.mark.parametrize("card", ["4400 4301 2345 6789", "4400-4301-2345-6789", "4400430123456789"])
def test_card_formats(anon, card):
    r = anon.anonymize(f"Скинь на карту {card} и получишь процент")
    assert kinds(r) == ["CARD"]
    assert "6789" not in r.text


def test_iin_like_number_is_hidden(anon):
    r = anon.anonymize("ИИН 050101500123 нужен для оформления")
    assert "050101500123" not in r.text
    assert kinds(r) == ["NUM"]


def test_money_amounts_are_kept(anon):
    """Salary amounts are a useful signal for the classifier and are not personal data."""
    text = "Зарплата 350 000-450 000 тг, бонус 50 000 тг, күніне 30 000 тг"
    r = anon.anonymize(text)
    assert r.text == text
    assert r.entities == []


# ---------------------------------------------------------------- links and emails


def test_links(anon):
    r = anon.anonymize("Подробнее: https://Example.com/job?id=5. Или www.example.com/job?id=5")
    assert kinds(r) == ["LINK", "LINK"]
    assert r.entities[0] == r.entities[1]  # same URL, different spelling -> same placeholder
    assert r.text.endswith(">")
    assert ". Или" in r.text  # sentence dot after the link is kept


def test_bare_domain_and_whatsapp_link(anon):
    r = anon.anonymize("Пиши в wa.me/77011234567 или смотри bit.ly/abc123")
    assert kinds(r) == ["LINK", "LINK"]
    assert "7701" not in r.text


def test_email_is_not_mistaken_for_handle(anon):
    r = anon.anonymize("Резюме на hr.team@company.kz жіберіңіз")
    assert kinds(r) == ["EMAIL"]
    assert "company" not in r.text
    assert "жіберіңіз" in r.text


# ---------------------------------------------------------------- whole messages


def test_mixed_russian_kazakh_message(anon):
    text = ("Жұмыс бар! Карта керек, оплата сразу 15%. Пиши @drop_boss, бот @drop_pay_bot, "
            "тел +7 705 111 22 33, карта 5169 4931 1234 5678, сайт https://easy-money.kz")
    r = anon.anonymize(text)
    assert sorted(kinds(r)) == ["BOT", "CARD", "HANDLE", "LINK", "PHONE"]
    for secret in ["drop_boss", "drop_pay_bot", "705", "5169", "easy-money"]:
        assert secret not in r.text
    assert r.text.startswith("Жұмыс бар! Карта керек, оплата сразу 15%.")


def test_text_without_identifiers_is_unchanged(anon):
    text = "Әже, сәлем! Бүгін ауа райы жақсы 🙂"
    assert anon.anonymize(text).text == text  # Kazakh letters and emoji preserved


def test_nfc_normalization(anon):
    decomposed = "й"  # "и" + combining breve, looks like "й"
    assert anon.anonymize(f"мо{decomposed}").text == "мой"


# ---------------------------------------------------------------- hashing properties


def test_same_entity_same_hash_across_messages(anon):
    a = anon.anonymize("пиши @drop_boss").entities
    b = anon.anonymize("Тек @DROP_BOSS жазыңыз").entities
    assert a == b


def test_different_salt_gives_different_hash():
    a = Anonymizer("salt-one-0123456789").anonymize("@drop_boss").entities
    b = Anonymizer("salt-two-0123456789").anonymize("@drop_boss").entities
    assert a != b


def test_empty_salt_is_rejected():
    with pytest.raises(ValueError):
        Anonymizer("")


def test_extract_placeholders_roundtrip(anon):
    r = anon.anonymize("@drop_boss, +7 705 111 22 33, https://example.com")
    assert extract_placeholders(r.text) == r.entities


def test_pseudonym_for_source(anon):
    assert anon.pseudonym("SRC", "My Channel") == anon.pseudonym("SRC", "  my channel ")
    assert re.fullmatch(r"SRC_[0-9a-f]{8}", anon.pseudonym("SRC", "My Channel"))
