"""Annotation statistics: Cohen's kappa, % agreement, class and language distribution.

Kappa measures agreement of the two independent annotators AFTER removing the agreement that
would happen by chance:
    kappa = (observed agreement - chance agreement) / (1 - chance agreement)
1.0 = perfect, 0 = no better than chance. Computed on REAL messages only (synthetic ones are
not annotated by people), before the third person resolves disagreements.

Command line:
    python -m radar.annotation_stats     # writes data/processed/annotation_stats.json
    python -m radar.annotation_stats --out my_stats.json
"""

import argparse
import json
from collections import Counter
from pathlib import Path

from sqlalchemy import select
from sqlalchemy.orm import Session

from radar.config import PROJECT_ROOT, get_db_path
from radar.db import LABELS, Message, make_engine, make_session_factory


def cohen_kappa(a: list[str], b: list[str]) -> float | None:
    """Cohen's kappa for two equally long label lists. None if it is undefined."""
    n = len(a)
    if n == 0 or n != len(b):
        return None
    observed = sum(x == y for x, y in zip(a, b, strict=True)) / n
    count_a, count_b = Counter(a), Counter(b)
    chance = sum(count_a[c] * count_b[c] for c in set(a) | set(b)) / (n * n)
    if chance == 1:  # both always gave the same single label: kappa is 0/0
        return None
    return (observed - chance) / (1 - chance)


def compute_stats(session: Session) -> dict:
    real = session.scalars(select(Message).where(Message.is_synthetic.is_(False))).all()
    both = [m for m in real if m.annotator_1 and m.annotator_2]
    a1 = [m.annotator_1 for m in both]
    a2 = [m.annotator_2 for m in both]
    kappa = cohen_kappa(a1, a2)
    agreement = sum(x == y for x, y in zip(a1, a2, strict=True)) / len(both) if both else None

    final = [m for m in real if m.final_label]
    confusion = {x: {y: 0 for y in LABELS} for x in LABELS}
    for x, y in zip(a1, a2, strict=True):
        confusion[x][y] += 1

    return {
        "data_kind": "real",
        "real_messages": len(real),
        "annotated_by_both": len(both),
        "with_final_label": len(final),
        "cohen_kappa": None if kappa is None else round(kappa, 4),
        "percent_agreement": None if agreement is None else round(100 * agreement, 2),
        "annotator_confusion": confusion,  # rows = annotator 1, columns = annotator 2
        "class_distribution_final": dict(Counter(m.final_label for m in final)),
        "language_distribution_final": dict(Counter(m.language for m in final)),
        "class_by_language_final": {
            lang: dict(Counter(m.final_label for m in final if m.language == lang))
            for lang in sorted({m.language for m in final})
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Annotation statistics -> JSON.")
    parser.add_argument("--out", type=Path,
                        default=PROJECT_ROOT / "data" / "processed" / "annotation_stats.json")
    args = parser.parse_args()
    session = make_session_factory(make_engine(get_db_path()))()
    stats = compute_stats(session)
    session.close()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(stats, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
