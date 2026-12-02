"""Go / no-go checkpoint of 2026-12-13 (research plan, section 3).

    python -m radar.gate

Counts REAL messages (no synthetic) that have a final, human-adjudicated label:
    >= 300 SUSPICIOUS_RECRUITMENT and >= 300 LEGITIMATE_JOB  -> GO: full plan
    otherwise -> NO-GO: the graph becomes a secondary, exploratory result; the main contribution
    is the classifier + dataset + linguistic analysis.
"""

import sys
from collections import Counter

from sqlalchemy import func, select
from sqlalchemy.orm import Session

from radar.config import get_db_path
from radar.db import LABELS, Message, make_engine, make_session_factory

REQUIRED_PER_CLASS = 300


def gate_counts(session: Session) -> dict:
    real = Message.is_synthetic.is_(False)
    rows = session.execute(
        select(Message.final_label, func.count()).where(real, Message.final_label.is_not(None))
        .group_by(Message.final_label)).all()
    counts = Counter(dict(rows))
    unlabelled = session.scalar(
        select(func.count()).select_from(Message).where(real, Message.final_label.is_(None)))
    return {
        "counts": {label: counts.get(label, 0) for label in LABELS},
        "real_without_final_label": unlabelled,
        "go": all(counts.get(label, 0) >= REQUIRED_PER_CLASS
                  for label in ("SUSPICIOUS_RECRUITMENT", "LEGITIMATE_JOB")),
    }


def main() -> None:
    session = make_session_factory(make_engine(get_db_path()))()
    result = gate_counts(session)
    session.close()
    print("Real messages with a final label (synthetic excluded):")
    for label, n in result["counts"].items():
        need = f"  (need {REQUIRED_PER_CLASS})" if label != "OTHER" else ""
        print(f"  {label:24s} {n:5d}{need}")
    print(f"  real, not labelled yet   {result['real_without_final_label']:5d}")
    print("VERDICT:", "GO" if result["go"] else "NO-GO")
    if not result["go"]:
        print("  -> graph becomes a secondary exploratory result; main contribution is the "
              "classifier + dataset + linguistic analysis.")
    sys.exit(0 if result["go"] else 1)


if __name__ == "__main__":
    main()
