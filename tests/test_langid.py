import pytest

from radar.nlp.langid import detect_language


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Срочно нужны люди с картой, оплата сразу, пиши в Telegram", "ru"),
        ("Требуется продавец в магазин, график 5/2", "ru"),
        ("Үйден жұмыс! Картаңыз керек, күніне 30 000 тг табыс", "kk"),
        ("Бүгін Алматыда күн жылы", "kk"),
        ("Жұмыс бар, карта керек. Оплата сразу, 15% с каждого перевода, пиши", "mixed"),
        ("Сәлем всем! Ертең встреча выпускников, кто идёт?", "mixed"),
        ("12345 !!!", "ru"),  # no evidence -> default
    ],
)
def test_detect_language(text, expected):
    assert detect_language(text) == expected
