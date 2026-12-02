import csv

import pytest

from radar.ingest.anonymizer import Anonymizer
from radar.models.rules import MAX_SCORE, classify
from tests.conftest import DEMO_CSV, TEST_SALT

S, L, OT = "SUSPICIOUS_RECRUITMENT", "LEGITIMATE_JOB", "OTHER"


def test_card_handover_alone_is_suspicious():
    r = classify("Нужна твоя карта, оформим карту на тебя")
    assert r.label == S and "card_or_account_handover" in r.fired_groups


def test_result_explains_itself():
    r = classify("Нужна карта для переводов, 10% с каждого перевода. Только Telegram, срочно!")
    assert r.label == S
    assert {"payment_for_transfers", "card_or_account_handover", "only_messenger",
            "urgency"} <= set(r.fired_groups)
    assert 0 < r.score <= MAX_SCORE
    assert all(i["matched"] and i["weight"] > 0 for i in r.indicators)


def test_kazakh_post():
    r = classify("Үйден жұмыс! Картаңыз керек, күніне 30 000 тг табыс. Тек Telegram арқылы жазыңыз")
    assert r.label == S


def test_lookalike_letters_do_not_hide_keywords():
    assert classify("Нужнa кapтa, oплaтa зa пepeвoды, тoлькo Telegram").label == S


def test_unrealistic_amounts_per_day_and_week():
    assert "unrealistic_pay" in classify("платим 50 000 тг в день").fired_groups
    assert "unrealistic_pay" in classify("заработок 200 000 тг в неделю").fired_groups
    assert "unrealistic_pay" not in classify("платим 5 000 тг в день").fired_groups


def test_normal_vacancy_is_legitimate_even_with_payment_to_card():
    r = classify("Требуется курьер, график 5/2, оформление по ТК РК, зарплата на карту компании")
    assert r.label == L


def test_credit_ad_and_chat_are_other():
    assert classify("Кредит на карту за 15 минут без справок").label == OT
    assert classify("Кто знает хороший сервис по ремонту телефонов в Астане?").label == OT


def test_warning_about_scams_is_not_suspicious():
    r = classify("Внимание! Мошенники просят передать карту. Не передавайте карту третьим лицам.")
    assert r.label != S


@pytest.mark.parametrize("row", list(csv.DictReader(open(DEMO_CSV, encoding="utf-8"))))
def test_demo_posts_sanity(row):
    """Smoke test on the invented demo set (NOT a measurement of quality)."""
    text = Anonymizer(TEST_SALT).anonymize(row["text"]).text
    assert classify(text).label == row["label"]
