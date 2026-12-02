"""Checker for hand-collected CSV files (data/raw/TEMPLATE_news.csv format).

Columns: text, source_url, date, source_type, language
  text         the quoted message, copied as it was published (it is anonymized on import)
  source_url   link to the article / vacancy where you found it (required, stored only as a hash)
  date         publication date, YYYY-MM-DD, not in the future
  source_type  news or job_site
  language     ru, kk or mixed (may stay empty: it is then detected automatically)

Reports every problem with its row number (row 1 = header): empty text or URL, URL that does not
start with http(s)://, wrong date, unknown source_type/language, the same quote from the same URL
twice, the same text twice, and a near-copy of another row. Exit code 1 if anything is wrong.

One article often quotes 3-4 different recruitment messages, so the same source_url in several rows
is fine. Only the pair (same URL + same normalized text) is a duplicate (docs/DECISIONS.md, D12).

Command line:
    python -m radar.ingest.validate_collection data/raw/my_news.csv
Then import (same anonymizer as everything else):
    python -m radar.ingest.csv_importer data/raw/my_news.csv --source-type news
        --dataset-version real-v1
"""

import argparse
import csv
import sys
from datetime import date, datetime
from pathlib import Path
from urllib.parse import urlparse

from radar.config import DEDUP_THRESHOLD
from radar.nlp.dedup import cluster_texts, prepare

REQUIRED_COLUMNS = ["text", "source_url", "date", "source_type", "language"]
MANUAL_SOURCE_TYPES = ("news", "job_site")
LANGUAGES = ("ru", "kk", "mixed")


def validate_rows(rows: list[dict], today: date | None = None) -> list[str]:
    """Return a list of problems (empty list = file is fine). Row numbers start at 2."""
    today = today or date.today()
    problems: list[str] = []
    seen_url_text: dict[tuple[str, str], int] = {}  # (url, normalized text) -> first row
    seen_texts: dict[str, int] = {}

    for number, row in enumerate(rows, start=2):
        text = (row.get("text") or "").strip()
        url = (row.get("source_url") or "").strip()

        if not text:
            problems.append(f"row {number}: text is empty")
        if not url:
            problems.append(f"row {number}: source_url is empty")
        else:
            parsed = urlparse(url)
            if parsed.scheme not in ("http", "https") or not parsed.netloc:
                problems.append(f"row {number}: source_url {url!r} is not an http(s) link")
            if text:
                key = (url.rstrip("/").lower(), prepare(text))
                if key in seen_url_text:
                    problems.append(f"row {number}: same source_url and same text as row "
                                    f"{seen_url_text[key]}")
                seen_url_text.setdefault(key, number)

        raw_date = (row.get("date") or "").strip()
        try:
            parsed_date = datetime.strptime(raw_date, "%Y-%m-%d").date()
            if parsed_date > today:
                problems.append(f"row {number}: date {raw_date} is in the future")
        except ValueError:
            problems.append(f"row {number}: date {raw_date!r} is not YYYY-MM-DD")

        source_type = (row.get("source_type") or "").strip()
        if source_type not in MANUAL_SOURCE_TYPES:
            problems.append(f"row {number}: source_type {source_type!r} must be one of "
                            f"{MANUAL_SOURCE_TYPES}")
        language = (row.get("language") or "").strip().lower()
        if language and language not in LANGUAGES:
            problems.append(f"row {number}: language {language!r} must be one of {LANGUAGES} "
                            "or empty")

        if text:
            text_key = prepare(text)
            if text_key in seen_texts:
                problems.append(f"row {number}: same text as row {seen_texts[text_key]}")
            seen_texts.setdefault(text_key, number)

    # Near-copies (not identical): one more pass over the rows that have text.
    with_text = [(n, (r.get("text") or "").strip()) for n, r in enumerate(rows, start=2)
                 if (r.get("text") or "").strip()]
    clusters = cluster_texts([t for _, t in with_text], DEDUP_THRESHOLD)
    for index, (number, text) in enumerate(with_text):
        first = clusters[index]
        exact_copy = prepare(text) == prepare(with_text[first][1])
        if first != index and not exact_copy:
            problems.append(f"row {number}: near-copy of row {with_text[first][0]} "
                            "(very similar text)")
    return problems


def main() -> None:
    parser = argparse.ArgumentParser(description="Validate a hand-collected CSV.")
    parser.add_argument("csv_path", type=Path)
    args = parser.parse_args()

    with open(args.csv_path, encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        missing = [c for c in REQUIRED_COLUMNS if c not in (reader.fieldnames or [])]
        if missing:
            print(f"missing columns: {missing}", file=sys.stderr)
            sys.exit(1)
        rows = list(reader)

    problems = validate_rows(rows)
    for problem in problems:
        print(problem)
    print(f"{len(rows)} rows checked, {len(problems)} problems")
    sys.exit(1 if problems else 0)


if __name__ == "__main__":
    main()
