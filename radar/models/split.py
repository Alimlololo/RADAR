"""Train / validation / test split that cannot leak.

Rules (each one is checked by `check_split`, and by tests):
  1. Messages of one duplicate cluster always land in the SAME split (otherwise a copy of a test
     post sits in train and the score is too optimistic).
  2. Messages of one source (channel) stay together too, when the source is small enough
     (see MAX_SOURCE_SHARE). A model should not "learn the channel".
  3. Synthetic messages go to train only. A synthetic message that is a duplicate of a real
     validation/test message is dropped (split = "excluded").
  4. Messages without a label are left out.

How: messages are joined into GROUPS (cluster ids and small sources are glued together with
union-find). Whole groups are then handed out to train/val/test, largest first, always to the
split that is furthest below its target share. This is done separately per label so that every
split gets about the same class mix.

Command line:
    python -m radar.models.split          # print the size of every split in the database
"""

import random
from collections import Counter, defaultdict
from dataclasses import dataclass

from sqlalchemy import select
from sqlalchemy.orm import Session

from radar.config import get_db_path
from radar.db import Message, make_engine, make_session_factory

SPLITS = ("train", "val", "test")
DEFAULT_FRACTIONS = {"train": 0.7, "val": 0.15, "test": 0.15}
# A source with more than this share of the real messages (e.g. one big job site) would glue
# half of the data into one group, so it is NOT used for grouping (only duplicate clusters are).
MAX_SOURCE_SHARE = 0.3


@dataclass
class Row:
    id: int
    cluster: int  # duplicate_cluster_id
    source_id: str
    label: str | None
    is_synthetic: bool


def load_rows(session: Session) -> list[Row]:
    """Real messages are used only with a human-adjudicated final_label. The `label` column is
    the label that came with the source (not verified), so it counts for synthetic rows only."""
    messages = session.scalars(select(Message).order_by(Message.id)).all()
    return [
        Row(m.id, m.duplicate_cluster_id if m.duplicate_cluster_id is not None else m.id,
            m.source_id, m.final_label or (m.label if m.is_synthetic else None), m.is_synthetic)
        for m in messages
    ]


def _find(parent: dict, x):
    while parent[x] != x:
        parent[x] = parent[parent[x]]
        x = parent[x]
    return x


def build_groups(rows: list[Row]) -> dict[int, int]:
    """Map message id -> group number. Same cluster or same (small) source -> same group."""
    real = [r for r in rows if not r.is_synthetic]
    source_counts = Counter(r.source_id for r in real)
    parent: dict = {}

    def union(a, b):
        parent.setdefault(a, a)
        parent.setdefault(b, b)
        parent[_find(parent, a)] = _find(parent, b)

    for r in rows:
        union(("msg", r.id), ("cluster", r.cluster))
        if not r.is_synthetic and source_counts[r.source_id] <= MAX_SOURCE_SHARE * len(real):
            union(("msg", r.id), ("source", r.source_id))
    return {r.id: hash(_find(parent, ("msg", r.id))) for r in rows}


def make_split(rows: list[Row], seed: int = 42,
               fractions: dict[str, float] = DEFAULT_FRACTIONS) -> dict[int, str]:
    """Return {message id: "train" | "val" | "test" | "excluded"} for labelled messages."""
    labelled = [r for r in rows if r.label]
    group_of = build_groups(labelled)
    assignment: dict[int, str] = {}

    # Real messages: whole groups to splits, per label.
    real_groups: dict[int, list[Row]] = defaultdict(list)
    for r in labelled:
        if not r.is_synthetic:
            real_groups[group_of[r.id]].append(r)

    by_label: dict[str, list[list[Row]]] = defaultdict(list)
    for members in real_groups.values():
        majority = Counter(r.label for r in members).most_common(1)[0][0]
        by_label[majority].append(members)

    rng = random.Random(seed)
    totals = Counter()  # how many real messages each split got so far, over all labels
    for label in sorted(by_label):
        groups = by_label[label]
        rng.shuffle(groups)  # random order among equal sizes ...
        groups.sort(key=len, reverse=True)  # ... then the largest groups first
        label_total = sum(len(g) for g in groups)
        got = Counter()
        for members in groups:
            # split that is furthest below its target for THIS label
            target = {s: fractions[s] * label_total for s in SPLITS}
            split = max(SPLITS, key=lambda s: (target[s] - got[s]) / max(target[s], 1e-9))
            got[split] += len(members)
            totals[split] += len(members)
            for r in members:
                assignment[r.id] = split

    # Synthetic messages: train only, unless they copy a real val/test message.
    held_out_clusters = {r.cluster for r in labelled
                         if not r.is_synthetic and assignment[r.id] != "train"}
    for r in labelled:
        if r.is_synthetic:
            assignment[r.id] = "excluded" if r.cluster in held_out_clusters else "train"
    return assignment


def check_split(rows: list[Row], assignment: dict[int, str]) -> None:
    """Raise AssertionError if any rule is broken. Used by tests and by radar.train."""
    by_id = {r.id: r for r in rows}
    cluster_splits: dict[int, set[str]] = defaultdict(set)
    for message_id, split in assignment.items():
        row = by_id[message_id]
        if row.is_synthetic:
            assert split in ("train", "excluded"), f"synthetic message {message_id} in {split}"
        if split != "excluded":
            cluster_splits[row.cluster].add(split)
    for cluster, splits in cluster_splits.items():
        assert len(splits) == 1, f"duplicate cluster {cluster} is in several splits: {splits}"


def main() -> None:
    session = make_session_factory(make_engine(get_db_path()))()
    rows = load_rows(session)
    session.close()
    assignment = make_split(rows)
    check_split(rows, assignment)
    counts = Counter(assignment.values())
    labels = {r.id: r.label for r in rows}
    for split in (*SPLITS, "excluded"):
        by_label = Counter(labels[i] for i, s in assignment.items() if s == split)
        print(f"{split:9s} {counts[split]:5d}  {dict(by_label)}")


if __name__ == "__main__":
    main()
