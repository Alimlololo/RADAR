"""Loader for hh.kz vacancies through the OFFICIAL HeadHunter API (candidates for LEGITIMATE_JOB).

No scraping: only the documented API (https://api.hh.ru, docs: https://dev.hh.ru) with an
application token. Without a token the vacancy search answers 403 (checked 2026-12-02), so the
loader refuses to start until HH_APP_TOKEN and HH_USER_AGENT are set in .env
(docs/DECISIONS.md, D9).

What is taken from each vacancy, and only in memory:
    title + salary line + description (HTML tags removed)  -> anonymized text
    employer id                                           -> source pseudonym (SRC_xxxxxxxx)
    vacancy link                                          -> salted hash
    publication time                                      -> timestamp (UTC)
The API's "contacts" field is never read. Everything goes through the same code as the CSV
importer (row_to_message: anonymizer, language ID, checks), so raw text never reaches the disk.

Every vacancy gets label=LEGITIMATE_JOB "by origin" (source_type=job_site). That is NOT the
final label: like every real post, it still goes to the two annotators (Label Studio), because
a scam can also be published as a vacancy.

Command line:
    python -m radar.ingest.hh_loader --text "подработка" --max 300 --dataset-version real-v1
    python -m radar.ingest.hh_loader --text "курьер" --max 100 --dataset-version real-v1
Running it again is safe: vacancies already in the database are skipped.
"""

import argparse
import json
import re
import sys
import time
from collections.abc import Callable
from datetime import UTC, datetime
from html import unescape
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen

from sqlalchemy.orm import Session

from radar.config import get_db_path, get_hh_credentials, get_salt
from radar.db import make_engine, make_session_factory
from radar.ingest.anonymizer import Anonymizer
from radar.ingest.csv_importer import ImportReport, ImportRowError, add_if_new, row_to_message

API_URL = "https://api.hh.ru"
KAZAKHSTAN_AREA = "40"  # hh area id of Kazakhstan (GET /areas/40)
PER_PAGE = 100  # the API allows at most 100 results per page
API_DEPTH_LIMIT = 2000  # the API returns at most 2000 results for one search
PAUSE_SECONDS = 0.5  # wait between requests: be polite to the API

# fetch(path, params) -> parsed JSON. Tests replace it with a fake that returns prepared JSON.
Fetcher = Callable[[str, dict], dict]


class HhApiError(RuntimeError):
    """The API refused or failed. The message says what to do."""


def make_fetcher(token: str, user_agent: str) -> Fetcher:
    """Return a function that calls the hh API with our token and User-Agent."""

    def fetch(path: str, params: dict) -> dict:
        url = f"{API_URL}{path}?{urlencode(params)}"
        headers = {"Authorization": f"Bearer {token}", "User-Agent": user_agent,
                   "HH-User-Agent": user_agent}
        try:
            with urlopen(Request(url, headers=headers), timeout=30) as response:
                return json.load(response)
        except HTTPError as err:
            if err.code in (401, 403):
                raise HhApiError(f"hh API answered {err.code}: the token is missing, wrong or "
                                 "expired. Check HH_APP_TOKEN in .env.") from err
            raise HhApiError(f"hh API answered {err.code} for {path}") from err
        except URLError as err:
            raise HhApiError(f"no connection to the hh API: {err.reason}") from err

    return fetch


# --------------------------------------------------------------------------- vacancy -> row

BLOCK_END_RE = re.compile(r"(?i)<br\s*/?>|</(p|li|ul|ol|div|h\d)>")
TAG_RE = re.compile(r"<[^>]+>")


def html_to_text(html: str) -> str:
    """'<p>Курьер</p><ul><li>график 5/2</li></ul>' -> 'Курьер\\nграфик 5/2'."""
    text = BLOCK_END_RE.sub("\n", html)  # end of a paragraph / list item = new line
    text = unescape(TAG_RE.sub(" ", text))  # drop the other tags, turn &nbsp; etc. into letters
    lines = (" ".join(line.split()) for line in text.splitlines())
    return "\n".join(line for line in lines if line)


def salary_line(salary: dict | None) -> str:
    """{'from': 200000, 'to': None, 'currency': 'KZT'} -> 'Зарплата: от 200000 KZT'.

    Kept because a vacancy page shows it and Telegram posts mention pay too; without it the
    model could learn "no sum = legitimate", which is a shortcut, not a signal."""
    if not salary or not (salary.get("from") or salary.get("to")):
        return ""
    parts = []
    if salary.get("from"):
        parts.append(f"от {salary['from']}")
    if salary.get("to"):
        parts.append(f"до {salary['to']}")
    return f"Зарплата: {' '.join(parts)} {salary.get('currency') or ''}".strip()


def to_utc_iso(published_at: str | None) -> str:
    """'2026-12-01T10:15:00+0300' -> '2026-12-01T07:15:00' (UTC, without the offset)."""
    if not published_at:
        return ""
    moment = datetime.strptime(published_at, "%Y-%m-%dT%H:%M:%S%z")
    return moment.astimezone(UTC).replace(tzinfo=None).isoformat()


def vacancy_to_row(vacancy: dict) -> dict:
    """One vacancy (API JSON) -> a row for csv_importer.row_to_message. Raw text, in memory only."""
    parts = [vacancy.get("name") or "", salary_line(vacancy.get("salary")),
             html_to_text(vacancy.get("description") or "")]
    employer = vacancy.get("employer") or {}
    return {
        "text": "\n".join(p for p in parts if p),
        # Vacancies of one employer often share a template, so the employer is the "source":
        # the split keeps them together (radar/models/split.py). Stored only as a pseudonym.
        "source": f"hh.kz/employer/{employer.get('id') or employer.get('name') or 'unknown'}",
        "source_url": vacancy.get("alternate_url") or "",
        "timestamp": to_utc_iso(vacancy.get("published_at")),
        "label": "LEGITIMATE_JOB",
        "source_type": "job_site",
    }


# --------------------------------------------------------------------------- loading


def search_ids(fetch: Fetcher, text: str, area: str, max_vacancies: int,
               pause: float = PAUSE_SECONDS) -> list[str]:
    """Page through GET /vacancies and collect up to `max_vacancies` vacancy ids."""
    ids: list[str] = []
    page = 0
    while len(ids) < max_vacancies and (page + 1) * PER_PAGE <= API_DEPTH_LIMIT:
        result = fetch("/vacancies", {"host": "hh.kz", "area": area, "text": text,
                                      "per_page": PER_PAGE, "page": page,
                                      "order_by": "publication_time"})
        ids += [item["id"] for item in result.get("items", []) if item["id"] not in ids]
        page += 1
        if page >= result.get("pages", 0):
            break
        time.sleep(pause)
    return ids[:max_vacancies]


def load_vacancies(session: Session, anonymizer: Anonymizer, fetch: Fetcher, text: str,
                   max_vacancies: int, dataset_version: str, area: str = KAZAKHSTAN_AREA,
                   pause: float = PAUSE_SECONDS) -> ImportReport:
    """Search, download every vacancy, anonymize, save. All-or-nothing, like the CSV importer."""
    report = ImportReport()
    seen: set[tuple[str, str]] = set()
    ids = search_ids(fetch, text, area, max_vacancies, pause)
    for number, vacancy_id in enumerate(ids, start=1):
        # The search result has only a short snippet; the full description needs one more call.
        vacancy = fetch(f"/vacancies/{vacancy_id}", {"host": "hh.kz"})
        message = row_to_message(vacancy_to_row(vacancy), number, anonymizer, "job_site",
                                 dataset_version)
        del vacancy  # the raw API answer is not kept after this point
        if message is None:
            report.skipped_empty += 1
        elif add_if_new(session, message, seen):
            report.inserted += 1
        else:
            report.skipped_duplicates += 1
        time.sleep(pause)
    session.commit()
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Load hh.kz vacancies via the official API.")
    parser.add_argument("--text", default="", help="search words, e.g. 'подработка' or 'курьер'")
    parser.add_argument("--max", type=int, default=300, dest="max_vacancies")
    parser.add_argument("--area", default=KAZAKHSTAN_AREA, help="hh area id (40 = Kazakhstan)")
    parser.add_argument("--dataset-version", default="real-v1")
    args = parser.parse_args()

    try:
        token, user_agent = get_hh_credentials()
    except RuntimeError as err:
        print(err, file=sys.stderr)
        sys.exit(1)

    anonymizer = Anonymizer(get_salt())
    session = make_session_factory(make_engine(get_db_path()))()
    try:
        report = load_vacancies(session, anonymizer, make_fetcher(token, user_agent), args.text,
                                args.max_vacancies, args.dataset_version, args.area)
    except (HhApiError, ImportRowError) as err:
        session.rollback()
        print(f"Load failed, nothing saved: {err}", file=sys.stderr)
        sys.exit(1)
    finally:
        session.close()

    print(f"inserted={report.inserted} duplicates_skipped={report.skipped_duplicates} "
          f"empty_skipped={report.skipped_empty} db={get_db_path()}")


if __name__ == "__main__":
    main()
