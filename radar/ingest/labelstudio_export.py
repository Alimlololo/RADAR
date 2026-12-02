"""Export anonymized messages as Label Studio tasks (JSON).

Only the anonymized text goes to Label Studio. Annotators never see real handles or phones.
They also do not see where a post came from (source_type, origin label): the class is decided
from the text alone (docs/LABELING_GUIDE.md), and "job_site" next to a post would push towards
LEGITIMATE_JOB.

Command line:
    python -m radar.ingest.labelstudio_export --out data/processed/labelstudio_tasks.json
    python -m radar.ingest.labelstudio_export --only-unlabelled --real-only --dataset-version v1
    python -m radar.ingest.labelstudio_export --only-disagreements --out adj_tasks.json
        (after importing the A and B exports: tasks for the adjudicator's project)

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
                only_unlabelled: bool = False, real_only: bool = False,
                only_disagreements: bool = False) -> list[dict]:
    query = select(Message).order_by(Message.id)
    if dataset_version:
        query = query.where(Message.dataset_version == dataset_version)
    if only_unlabelled:
        query = query.where(Message.final_label.is_(None))
    if real_only:  # synthetic posts are not annotated by people
        query = query.where(Message.is_synthetic.is_(False))
    if only_disagreements:  # both annotators answered, differently, and nobody decided yet
        query = query.where(Message.annotator_1.is_not(None), Message.annotator_2.is_not(None),
                            Message.annotator_1 != Message.annotator_2,
                            Message.final_label.is_(None))

    return [
        {
            "data": {
                "radar_id": m.id,  # used to bring the annotations back into SQLite (Phase 2)
                "text_anonymized": m.text_anonymized,
                "language": m.language,
            }
        }
        for m in session.scalars(query)
    ]


def main() -> None:
    parser = argparse.ArgumentParser(description="Export anonymized messages to Label Studio.")
    parser.add_argument("--out", type=Path, default=Path("data/processed/labelstudio_tasks.json"))
    parser.add_argument("--dataset-version")
    parser.add_argument("--only-unlabelled", action="store_true")
    parser.add_argument("--real-only", action="store_true", help="leave out synthetic posts")
    parser.add_argument("--only-disagreements", action="store_true",
                        help="only posts where annotator 1 and 2 disagree (for the adjudicator)")
    args = parser.parse_args()

    session = make_session_factory(make_engine(get_db_path()))()
    tasks = build_tasks(session, args.dataset_version, args.only_unlabelled, args.real_only,
                        args.only_disagreements)
    session.close()

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(tasks, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"exported {len(tasks)} tasks -> {args.out}")


if __name__ == "__main__":
    main()
