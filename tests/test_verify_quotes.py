"""Tests for scripts/verify_quotes.py, without network. All phrases here are invented: no quote
from data/raw is copied into the (public) repository."""

import gzip
import importlib.util
import ssl
import urllib.error

from tests.conftest import PROJECT_ROOT

# scripts/ is not a package, so the module is loaded from its file path.
_spec = importlib.util.spec_from_file_location(
    "verify_quotes", PROJECT_ROOT / "scripts" / "verify_quotes.py")
verify_quotes = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(verify_quotes)

quote_found = verify_quotes.quote_found
normalize = verify_quotes.normalize
new_verification = verify_quotes.new_verification


# ------------------------------------------------------------------ normalization

def test_yo_and_ye_are_the_same_letter():
    assert quote_found("Зеленый чай в офисе", "В статье: «Зелёный чай в офисе» и печенье.")


def test_all_quote_marks_and_dashes_are_equal():
    page = "Пишут: «тестовая фраза» — пример – 5%"
    assert quote_found('"тестовая фраза" - пример - 5%', page)
    assert quote_found("„тестовая фраза“ – пример — 5%", page)


def test_non_breaking_space_inside_a_number():
    assert quote_found("оклад от 50 000 тенге в месяц", "оклад от 50 000 тенге в месяц")


def test_latin_look_alike_letter_in_a_cyrillic_word():
    assert quote_found("Новый офис открыт", "Hовый офис открыт")  # Latin H on the page
    assert quote_found("Hовый офис открыт", "Новый офис открыт")  # Latin H in the quote


def test_latin_brand_names_are_not_changed():
    assert normalize("оплата через Kaspi Pay", homoglyphs=True) == "оплата через kaspi pay"
    assert quote_found("оплата через Kaspi Pay", "Сказано: оплата через Kaspi Pay!")


def test_a_different_text_is_not_found():
    page = "Ищем повара в кафе, график 2/2"
    assert not quote_found("Ищем бариста в кафе", page)
    assert not quote_found("график 5/2", page)


def test_text_inside_script_and_style_is_ignored():
    html = ("<html><head><style>.x{content:'скрытая фраза один'}</style>"
            "<script>var q = 'скрытая фраза два';</script></head>"
            "<body><p>Видимый текст статьи</p><noscript>скрыто</noscript></body></html>")
    parser = verify_quotes._TextExtractor()
    parser.feed(html)
    visible = " ".join(parser.parts)
    assert "Видимый текст статьи" in visible
    assert not quote_found("скрытая фраза один", visible)
    assert not quote_found("скрытая фраза два", visible)
    assert "скрыто" not in visible


# ------------------------------------------------------------------ downloading (fake network)

class FakeResponse:
    def __init__(self, body: bytes, encoding: str = ""):
        self.body = body
        self.headers = FakeHeaders(encoding)

    def read(self):
        return self.body

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False


class FakeHeaders:
    def __init__(self, encoding):
        self.encoding = encoding

    def get_content_charset(self):
        return "utf-8"

    def get(self, name, default=""):
        return self.encoding if name == "Content-Encoding" else default


def test_gzip_page_is_decompressed(monkeypatch):
    html = "<p>Сжатая страница: «тестовая фраза»</p>".encode()
    monkeypatch.setattr(verify_quotes.urllib.request, "urlopen",
                        lambda request, timeout: FakeResponse(gzip.compress(html), "gzip"))
    text, status = verify_quotes.fetch_text("https://news.example.kz/a")
    assert status == "ok" and quote_found("тестовая фраза", text)


def test_broken_certificate_chain_is_ssl_error_not_ignored(monkeypatch):
    def refuse(request, timeout):
        raise urllib.error.URLError(ssl.SSLCertVerificationError(
            1, "certificate verify failed: unable to get local issuer certificate"))
    monkeypatch.setattr(verify_quotes.urllib.request, "urlopen", refuse)
    assert verify_quotes.fetch_text("https://news.example.kz/a") == (None, "ssl_error")


# ------------------------------------------------------------------ what --write may change

def test_page_not_loaded_keeps_the_previous_value():
    row = {"quote_verified": "true", "verified_by": "script"}
    assert new_verification(row, "ssl_error", found=False) == ("true", "script")
    assert new_verification(row, "http_403", found=False) == ("true", "script")
    assert new_verification({"quote_verified": "false"}, "error:URLError", False) == ("false", "")


def test_false_only_when_page_loaded_and_quote_missing():
    row = {"quote_verified": "true", "verified_by": "script"}
    assert new_verification(row, "ok", found=False) == ("false", "script")
    assert new_verification({"quote_verified": "false"}, "ok", found=True) == ("true", "script")


def test_rows_checked_by_hand_are_never_changed():
    row = {"quote_verified": "true", "verified_by": "manual 2026-12-02"}
    for status, found in [("ok", False), ("ok", True), ("ssl_error", False), ("http_404", False)]:
        assert new_verification(row, status, found) == ("true", "manual 2026-12-02")
