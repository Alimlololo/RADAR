import csv

import pytest
from sqlalchemy import func, select

from radar.db import Message
from radar.ingest.csv_importer import ImportRowError, import_csv
from tests.conftest import DEMO_CSV


def write_csv(path, rows):
    with open(path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    return path


def count(session):
    return session.scalar(select(func.count()).select_from(Message))


def test_demo_csv_imports_20_posts(session, anonymizer):
    report = import_csv(DEMO_CSV, session, anonymizer, dataset_version="demo-v1")
    assert report.inserted == 20
    assert count(session) == 20
    labels = session.scalars(select(Message.label)).all()
    assert set(labels) == {"SUSPICIOUS_RECRUITMENT", "LEGITIMATE_JOB", "OTHER"}
    assert all(session.scalars(select(Message.is_synthetic)).all())


def test_no_raw_identifiers_reach_the_database_file(session, anonymizer, db_path):
    """Read the raw bytes of the SQLite file: no handle, phone, card, link or source name."""
    import_csv(DEMO_CSV, session, anonymizer, dataset_version="demo-v1")
    session.close()
    raw = db_path.read_bytes()
    for secret in ["demo_easy_money01", "demo_pay_helper_bot", "700 000 00 01", "4000 0000",
                   "example.com", "example.org", "hr@", "demo_channel_a", "demo_jobsite"]:
        assert secret.encode("utf-8") not in raw, secret


def test_reimport_skips_duplicates(session, anonymizer):
    import_csv(DEMO_CSV, session, anonymizer, dataset_version="demo-v1")
    report = import_csv(DEMO_CSV, session, anonymizer, dataset_version="demo-v1")
    assert report.inserted == 0
    assert report.skipped_duplicates == 20
    assert count(session) == 20


def test_shared_handle_links_posts_after_anonymization(session, anonymizer):
    """Posts 1, 3 and 4 of the demo set mention the same account -> same placeholder."""
    import_csv(DEMO_CSV, session, anonymizer, dataset_version="demo-v1")
    placeholder = "<HANDLE_" + anonymizer.hash_value("HANDLE", "demo_easy_money01") + ">"
    rows = session.scalars(select(Message).where(Message.text_anonymized.contains(placeholder)))
    assert len(rows.all()) == 3


def test_language_is_detected_when_missing(session, anonymizer, tmp_path):
    path = write_csv(tmp_path / "p.csv", [
        {"text": "Үйден жұмыс, картаңыз керек", "source_type": "news"},
        {"text": "Нужна твоя карта, оплата сразу", "source_type": "news"},
    ])
    import_csv(path, session, anonymizer, dataset_version="t")
    assert session.scalars(select(Message.language).order_by(Message.id)).all() == ["kk", "ru"]


def test_invalid_label_aborts_whole_import(session, anonymizer, tmp_path):
    path = write_csv(tmp_path / "bad.csv", [
        {"text": "нормальный пост", "label": "OTHER"},
        {"text": "плохой пост", "label": "SCAM"},
    ])
    with pytest.raises(ImportRowError, match="row 3"):
        import_csv(path, session, anonymizer, dataset_version="t")
    session.rollback()
    assert count(session) == 0


def test_synthetic_flag_requires_synthetic_source_type(session, anonymizer, tmp_path):
    path = write_csv(tmp_path / "s.csv", [
        {"text": "пост", "source_type": "news", "is_synthetic": "true"},
    ])
    with pytest.raises(ImportRowError, match="synthetic"):
        import_csv(path, session, anonymizer, dataset_version="t")


def test_missing_text_column(session, anonymizer, tmp_path):
    path = write_csv(tmp_path / "x.csv", [{"body": "пост"}])
    with pytest.raises(ImportRowError, match="text"):
        import_csv(path, session, anonymizer, dataset_version="t")


def test_masked_contacts_do_not_reach_the_database_file(session, anonymizer, db_path, tmp_path):
    """Same raw-bytes check, but every contact is disguised (ru / kk / mixed)."""
    rows = [
        {"text": "Пиши @ zhanna_masked1 срочно"},
        {"text": "Пиши t . me / zhanna_masked2 срочно"},
        {"text": "Пиши @іvаn_mаsked3 срочно"},                       # Cyrillic look-alikes
        {"text": "Пиши @zha​nna_masked4 срочно"},                # zero-width space
        {"text": "Звони 8.777.555.44.33 сегодня"},
        {"text": "Звони восемь семь ноль один девять восемь семь шесть пять четыре три"},
        {"text": "Жазыңыз: сегіз жеті жеті жеті бес бес бес төрт төрт үш үш"},
        {"text": "Жұмыс бар, жаз masked5 (at) mail (dot) ru"},
        {"text": "Карта 5169.1234.5678.9012 керек"},
        {"text": "Сайт: masked6 . kz деп жаз"},
    ]
    import_csv(write_csv(tmp_path / "masked.csv", rows), session, anonymizer,
               dataset_version="t", default_source_type="news")
    session.close()
    raw = db_path.read_bytes()
    for secret in ["zhanna_masked", "ivan_masked", "іvаn", "8.777", "777 555", "7775554433",
                   "восемь семь ноль", "сегіз жеті", "87019876543", "87775554433",
                   "5169", "masked5", "masked6", "mail (dot)", "t . me", "@ z"]:
        assert secret.encode("utf-8") not in raw, secret
