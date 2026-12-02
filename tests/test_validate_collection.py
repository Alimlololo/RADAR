import csv
import sqlite3
from datetime import date

from radar.ingest.csv_importer import import_csv
from radar.ingest.validate_collection import REQUIRED_COLUMNS, validate_rows
from tests.conftest import PROJECT_ROOT

TODAY = date(2026, 12, 10)


def good(**changes):
    row = {"text": "Ищу людей с картой, плачу за переводы, пиши в телеграм",
           "source_url": "https://news.example.kz/a/1", "date": "2026-11-20",
           "source_type": "news", "language": "ru"}
    row.update(changes)
    return row


def test_template_has_the_documented_columns():
    header = (PROJECT_ROOT / "data/raw/TEMPLATE_news.csv").read_text(encoding="utf-8").strip()
    assert header.split(",") == REQUIRED_COLUMNS


def test_good_file_has_no_problems():
    rows = [good(), good(text="Совсем другой текст про вакансию курьера в Алматы",
                         source_url="https://news.example.kz/a/2", source_type="job_site")]
    assert validate_rows(rows, TODAY) == []


def test_empty_url_and_text():
    rows = [good(source_url=""), good(text="", source_url="https://x.kz/2")]
    problems = validate_rows(rows, TODAY)
    assert "row 2: source_url is empty" in problems
    assert "row 3: text is empty" in problems


def test_bad_url_scheme():
    problems = validate_rows([good(source_url="news.kz/a")], TODAY)
    assert any("not an http(s) link" in p for p in problems)


def test_bad_and_future_dates():
    problems = validate_rows([good(date="20.11.2026"), good(date="2027-01-01",
                             source_url="https://x.kz/2", text="другой текст про работу")], TODAY)
    assert any("row 2" in p and "not YYYY-MM-DD" in p for p in problems)
    assert any("row 3" in p and "in the future" in p for p in problems)


def test_unknown_source_type_and_language():
    problems = validate_rows([good(source_type="blog", language="en")], TODAY)
    assert len(problems) == 2


def test_duplicate_url_text_and_near_copy():
    rows = [good(),
            good(text="Совсем другой пост про погоду в Алматы и дожди", source_url="https://news.example.kz/a/1/"),
            good(source_url="https://news.example.kz/a/3"),
            good(text=good()["text"] + "!", source_url="https://news.example.kz/a/4")]
    problems = validate_rows(rows, TODAY)
    assert not any(p.startswith("row 3:") for p in problems)  # other quote, same article: fine
    assert "row 4: same text as row 2" in problems
    assert any(p.startswith("row 5: near-copy of row 2") for p in problems)


def test_several_different_quotes_from_one_article_are_fine():
    other = "Совсем другая цитата: открой счёт на себя и получай процент с оборота"
    rows = [good(), good(text=other)]
    assert validate_rows(rows, TODAY) == []


def test_same_quote_from_same_article_is_an_error():
    rows = [good(), good(source_url="https://news.example.kz/a/1/")]  # trailing slash: same URL
    problems = validate_rows(rows, TODAY)
    assert "row 3: same source_url and same text as row 2" in problems


def test_template_csv_imports_through_anonymizer_and_url_is_only_a_hash(
        session, anonymizer, db_path, tmp_path):
    path = tmp_path / "news.csv"
    with open(path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=REQUIRED_COLUMNS)
        writer.writeheader()
        writer.writerow(good(text="Пиши @ zhanna_news1 или звони 8.701.123.45.67",
                             source_url="https://secretnews.kz/article/777"))
    import_csv(path, session, anonymizer, dataset_version="t", default_source_type="news")
    session.close()
    raw = db_path.read_bytes()
    for secret in ["zhanna_news1", "123.45.67", "secretnews", "article/777"]:
        assert secret.encode() not in raw, secret
    row = sqlite3.connect(db_path).execute(
        "select text_anonymized, source_url_hash, source_id, timestamp from messages").fetchone()
    assert "<HANDLE_" in row[0] and "<PHONE_" in row[0]
    assert len(row[1]) == 16 and row[2].startswith("SRC_") and row[3].startswith("2026-11-20")
