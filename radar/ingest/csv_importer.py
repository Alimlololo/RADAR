"""CSV importer: reads posts from a CSV file, anonymizes them in memory, stores them in SQLite.

The raw text never reaches the database: each row is anonymized right after it is read.

CSV columns (only `text` is required):
    text, label, source_type, source, source_url, timestamp, language, is_synthetic,
    annotator_1, annotator_2, final_label
    (the manual-collection template data/raw/TEMPLATE_news.csv uses `date` instead of `timestamp`
    and has no `source`: the site of source_url becomes the source)

    source      real channel / site name   -> stored only as a pseudonym (SRC_xxxxxxxx)
    source_url  link to the original post  -> stored only as a salted hash
    language    if empty, detected automatically (ru / kk / mixed)

Command line:
    python -m radar.ingest.csv_importer data/synthetic/demo_posts.csv --dataset-version demo-v1

Keep real CSVs in data/raw/ (git-ignored) and delete them after import (exception: published
news quotes are kept as the provenance record, see docs/DECISIONS.md, D12).
"""

import argparse
import csv
import hashlib
import sys
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from urllib.parse import urlparse

from sqlalchemy import select
from sqlalchemy.orm import Session

from radar.config import get_db_path, get_salt
from radar.db import LABELS, LANGUAGES, SOURCE_TYPES, Message, make_engine, make_session_factory
from radar.ingest.anonymizer import Anonymizer
from radar.nlp.langid import detect_language

TRUE_VALUES = {"1", "true", "yes", "y", "да"}


class ImportRowError(ValueError):
    """A CSV row is invalid. The message says which row and why."""


@dataclass
class ImportReport:
    inserted: int = 0
    skipped_duplicates: int = 0
    skipped_empty: int = 0


def _clean_label(value: str | None, row_number: int, column: str) -> str | None:
    value = (value or "").strip().upper()
    if not value:
        return None
    if value not in LABELS:
        raise ImportRowError(f"row {row_number}: {column}={value!r} is not one of {LABELS}")
    return value


def _parse_timestamp(value: str | None, row_number: int) -> datetime | None:
    value = (value or "").strip()
    if not value:
        return None
    try:
        return datetime.fromisoformat(value)
    except ValueError as err:
        raise ImportRowError(f"row {row_number}: timestamp {value!r} is not ISO format") from err


def site_of(url: str) -> str:
    """"https://www.news.kz/a/1" -> "news.kz" (empty string if there is no URL)."""
    return urlparse(url).netloc.lower().removeprefix("www.") if url else ""


def row_to_message(
    row: dict, row_number: int, anonymizer: Anonymizer, default_source_type: str,
    dataset_version: str,
) -> Message | None:
    """Turn one CSV row into an anonymized Message. Returns None for empty rows."""
    raw_text = (row.get("text") or "").strip()
    if not raw_text:
        return None

    text = anonymizer.anonymize(raw_text).text
    del raw_text  # the raw text is not kept anywhere after this point

    source_type = (row.get("source_type") or default_source_type).strip()
    if source_type not in SOURCE_TYPES:
        raise ImportRowError(f"row {row_number}: source_type={source_type!r} not in {SOURCE_TYPES}")

    is_synthetic = (row.get("is_synthetic") or "").strip().lower() in TRUE_VALUES
    if source_type == "synthetic":
        is_synthetic = True
    if is_synthetic and source_type != "synthetic":
        raise ImportRowError(f"row {row_number}: synthetic rows must have source_type=synthetic")

    language = (row.get("language") or "").strip().lower() or detect_language(text)
    if language not in LANGUAGES:
        raise ImportRowError(f"row {row_number}: language={language!r} not in {LANGUAGES}")

    source_url = (row.get("source_url") or "").strip()
    # No "source" column (manual collection template): the site of the URL is the source.
    source_name = (row.get("source") or "").strip() or site_of(source_url) or "unknown"

    return Message(
        text_anonymized=text,
        language=language,
        label=_clean_label(row.get("label"), row_number, "label"),
        source_type=source_type,
        source_id=anonymizer.pseudonym("SRC", source_name),
        source_url_hash=anonymizer.hash_value("URL", source_url, length=16) if source_url else None,
        timestamp=_parse_timestamp(row.get("timestamp") or row.get("date"), row_number),
        is_synthetic=is_synthetic,
        is_simulated=False,
        annotator_1=_clean_label(row.get("annotator_1"), row_number, "annotator_1"),
        annotator_2=_clean_label(row.get("annotator_2"), row_number, "annotator_2"),
        final_label=_clean_label(row.get("final_label"), row_number, "final_label"),
        dataset_version=dataset_version,
        content_hash=hashlib.sha256(text.encode("utf-8")).hexdigest(),
    )


def add_if_new(session: Session, message: Message, seen: set[tuple[str, str]]) -> bool:
    """Add `message` to the session unless the same text from the same source is already there
    (in the database, or earlier in this import: `seen`). Returns True if it was added.
    Also used by the hh.kz loader (radar/ingest/hh_loader.py)."""
    key = (message.content_hash, message.source_id)
    already_in_db = session.scalar(
        select(Message.id).where(
            Message.content_hash == message.content_hash,
            Message.source_id == message.source_id,
        )
    )
    if key in seen or already_in_db:
        return False
    seen.add(key)
    session.add(message)
    return True


def import_csv(
    csv_path: Path, session: Session, anonymizer: Anonymizer, dataset_version: str,
    default_source_type: str = "synthetic",
) -> ImportReport:
    """Import every row of `csv_path`. All-or-nothing: if one row is invalid, nothing is saved."""
    report = ImportReport()
    seen: set[tuple[str, str]] = set()

    # utf-8-sig also accepts CSV files saved by Excel (they start with an invisible BOM).
    with open(csv_path, encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        if not reader.fieldnames or "text" not in reader.fieldnames:
            raise ImportRowError("CSV must have a 'text' column")

        for row_number, row in enumerate(reader, start=2):  # row 1 is the header
            message = row_to_message(row, row_number, anonymizer, default_source_type,
                                     dataset_version)
            if message is None:
                report.skipped_empty += 1
                continue

            if add_if_new(session, message, seen):
                report.inserted += 1
            else:
                report.skipped_duplicates += 1

    session.commit()
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Import a CSV of posts (anonymized at ingest).")
    parser.add_argument("csv_path", type=Path)
    parser.add_argument("--dataset-version", default="v0")
    parser.add_argument("--source-type", default="synthetic", choices=SOURCE_TYPES,
                        help="used when a row has no source_type column")
    args = parser.parse_args()

    anonymizer = Anonymizer(get_salt())
    session = make_session_factory(make_engine(get_db_path()))()
    try:
        report = import_csv(args.csv_path, session, anonymizer, args.dataset_version,
                            args.source_type)
    except ImportRowError as err:
        print(f"Import failed, nothing saved: {err}", file=sys.stderr)
        sys.exit(1)
    finally:
        session.close()

    print(f"inserted={report.inserted} duplicates_skipped={report.skipped_duplicates} "
          f"empty_skipped={report.skipped_empty} db={get_db_path()}")


if __name__ == "__main__":
    main()
