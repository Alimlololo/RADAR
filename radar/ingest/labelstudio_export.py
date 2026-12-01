"""Export anonymized messages as Label Studio tasks (JSON).

Only the anonymized text goes to Label Studio. Annotators never see real handles or phones.

Command line:
    python -m radar.ingest.labelstudio_export --out data/processed/labelstudio_tasks.json
    python -m radar.ingest.labelstudio_export --only-unlabelled --dataset-version v1

Then in Label Studio: Project -> Import -> upload the JSON file.
"""

import argparse
import json
from pathlib import Path

from sqlalchemy import select
from sqlalchemy.orm import Session

from radar.config import get_db_path
from radar.db import Message, make_engine, make_session_factory


def build_tasks(session: Session, dataset_version: str | None = None,
                only_unlabelled: bool = False) -> list[dict]:
    query = select(Message).order_by(Message.id)
    if dataset_version:
        query = query.where(Message.dataset_version == dataset_version)
    if only_unlabelled:
        query = query.where(Message.final_label.is_(None))

    return [
        {
            "data": {
                "radar_id": m.id,  # used to bring the annotations back into SQLite (Phase 2)
                "text_anonymized": m.text_anonymized,
                "language": m.language,
                "source_type": m.source_type,
            }
        }
        for m in session.scalars(query)
    ]


def main() -> None:
    parser = argparse.ArgumentParser(description="Export anonymized messages to Label Studio.")
    parser.add_argument("--out", type=Path, default=Path("data/processed/labelstudio_tasks.json"))
    parser.add_argument("--dataset-version")
    parser.add_argument("--only-unlabelled", action="store_true")
    args = parser.parse_args()

    session = make_session_factory(make_engine(get_db_path()))()
    tasks = build_tasks(session, args.dataset_version, args.only_unlabelled)
    session.close()

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(tasks, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"exported {len(tasks)} tasks -> {args.out}")


if __name__ == "__main__":
    main()
