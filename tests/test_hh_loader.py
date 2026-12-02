"""hh.kz loader, tested against a FAKE API (no network). Every vacancy below is invented."""

import pytest
from sqlalchemy import select

from radar.db import Message
from radar.ingest import hh_loader
from radar.ingest.hh_loader import (
    html_to_text,
    load_vacancies,
    salary_line,
    search_ids,
    to_utc_iso,
    vacancy_to_row,
)


def fake_vacancy(vacancy_id: str, employer_id: str = "900001", description: str = "") -> dict:
    return {
        "id": vacancy_id,
        "name": f"Курьер {vacancy_id}",
        "salary": {"from": 250000, "to": None, "currency": "KZT", "gross": False},
        "description": description or (
            "<p><strong>Обязанности:</strong></p><ul><li>доставка заказов по г. Алматы</li>"
            f"<li>график 5/2, вакансия {vacancy_id}</li></ul>"
            "<p>Резюме: hr.demo@example.com, тел. +7 700 000 00 11</p>"),
        "employer": {"id": employer_id, "name": "ТОО Demo Logistics Example"},
        "alternate_url": f"https://hh.kz/vacancy/{vacancy_id}",
        "published_at": "2026-12-01T10:15:00+0300",
        # Must never be read by the loader:
        "contacts": {"name": "Demo Contactperson", "email": "contact.person@example.org"},
    }


class FakeApi:
    """Answers like the hh API: GET /vacancies (pages of ids) and GET /vacancies/{id}."""

    def __init__(self, vacancies: list[dict], per_page: int = 2):
        self.vacancies = {v["id"]: v for v in vacancies}
        self.per_page = per_page
        self.calls: list[str] = []

    def __call__(self, path: str, params: dict) -> dict:
        self.calls.append(path)
        if path == "/vacancies":
            ids = list(self.vacancies)
            page = params["page"]
            chunk = ids[page * self.per_page:(page + 1) * self.per_page]
            pages = (len(ids) + self.per_page - 1) // self.per_page
            return {"items": [{"id": i} for i in chunk], "pages": pages, "found": len(ids)}
        return self.vacancies[path.rsplit("/", 1)[1]]


def test_html_to_text_keeps_lines_and_letters():
    html = "<p>Даяшы қажет&nbsp;—&nbsp;Астана</p><ul><li>кесте 2/2</li><li>жалақы</li></ul>"
    assert html_to_text(html) == "Даяшы қажет — Астана\nкесте 2/2\nжалақы"


def test_salary_line():
    assert salary_line({"from": 200000, "to": 300000, "currency": "KZT"}) == (
        "Зарплата: от 200000 до 300000 KZT")
    assert salary_line({"from": None, "to": 150000, "currency": "KZT"}) == "Зарплата: до 150000 KZT"
    assert salary_line(None) == ""


def test_published_time_becomes_utc():
    assert to_utc_iso("2026-12-01T10:15:00+0300") == "2026-12-01T07:15:00"
    assert to_utc_iso(None) == ""


def test_vacancy_row_is_legitimate_job_and_ignores_contacts_field():
    row = vacancy_to_row(fake_vacancy("101"))
    assert row["label"] == "LEGITIMATE_JOB" and row["source_type"] == "job_site"
    assert row["text"].startswith("Курьер 101\nЗарплата: от 250000 KZT\nОбязанности:")
    assert "Demo Contactperson" not in row["text"]
    assert row["source"] == "hh.kz/employer/900001"


def test_search_pages_until_max(monkeypatch):
    monkeypatch.setattr(hh_loader.time, "sleep", lambda s: None)
    api = FakeApi([fake_vacancy(str(i)) for i in range(1, 8)], per_page=2)
    assert search_ids(api, "курьер", "40", max_vacancies=5) == ["1", "2", "3", "4", "5"]
    assert api.calls.count("/vacancies") == 3  # 2 + 2 + 2 ids, then stop at 5
    api.calls.clear()
    assert len(search_ids(api, "курьер", "40", max_vacancies=100)) == 7  # stops at the last page
    assert api.calls.count("/vacancies") == 4


def test_load_anonymizes_and_nothing_raw_reaches_the_database_file(
        session, anonymizer, db_path, monkeypatch):
    monkeypatch.setattr(hh_loader.time, "sleep", lambda s: None)
    api = FakeApi([fake_vacancy("101"), fake_vacancy("102", employer_id="900002")])
    report = load_vacancies(session, anonymizer, api, "курьер", 10, "test-v1")
    assert report.inserted == 2

    messages = session.scalars(select(Message).order_by(Message.id)).all()
    first = messages[0]
    assert first.label == "LEGITIMATE_JOB" and first.final_label is None  # still to annotate
    assert first.source_type == "job_site" and first.is_synthetic is False
    assert first.source_id.startswith("SRC_") and first.source_id != messages[1].source_id
    assert first.source_url_hash and first.language == "ru"
    assert first.timestamp.isoformat() == "2026-12-01T07:15:00"
    assert "<EMAIL_" in first.text_anonymized and "<PHONE_" in first.text_anonymized

    session.close()
    raw = db_path.read_bytes()
    for secret in ["hr.demo@", "700 000 00 11", "77000000011", "hh.kz/vacancy", "900001",
                   "Demo Logistics", "Demo Contactperson", "contact.person"]:
        assert secret.encode("utf-8") not in raw, secret


def test_reload_skips_vacancies_already_in_database(session, anonymizer, monkeypatch):
    monkeypatch.setattr(hh_loader.time, "sleep", lambda s: None)
    api = FakeApi([fake_vacancy("101"), fake_vacancy("102")])
    load_vacancies(session, anonymizer, api, "", 10, "test-v1")
    again = load_vacancies(session, anonymizer, api, "", 10, "test-v1")
    assert again.inserted == 0 and again.skipped_duplicates == 2


def test_api_error_saves_nothing(session, anonymizer, monkeypatch):
    monkeypatch.setattr(hh_loader.time, "sleep", lambda s: None)
    api = FakeApi([fake_vacancy("101"), fake_vacancy("102")])

    def failing(path, params):
        if path == "/vacancies/102":
            raise hh_loader.HhApiError("hh API answered 403")
        return api(path, params)

    with pytest.raises(hh_loader.HhApiError):
        load_vacancies(session, anonymizer, failing, "", 10, "test-v1")
    session.rollback()
    assert session.scalars(select(Message)).all() == []


def test_missing_credentials_give_a_clear_error(monkeypatch):
    from radar.config import get_hh_credentials
    monkeypatch.setenv("HH_APP_TOKEN", "")
    with pytest.raises(RuntimeError, match="dev.hh.ru"):
        get_hh_credentials()
    monkeypatch.setenv("HH_APP_TOKEN", "abc")
    monkeypatch.setenv("HH_USER_AGENT", "RadarResearch/0.1 (contact@example.com)")
    with pytest.raises(RuntimeError, match="HH_USER_AGENT"):
        get_hh_credentials()  # the placeholder e-mail from .env.example is refused
