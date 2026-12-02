"""Duplicate detection: exact copies and near-duplicates (copy-paste with small edits).

Why it matters: recruiters re-post the same text with another contact or amount. If one copy lands
in train and another in test, the model "remembers" instead of generalising and the test score is
too optimistic. So every group of copies gets one `duplicate_cluster_id`, and the train/val/test
split never separates a cluster (radar/models/split.py).

How it works (plain Python, no MinHash):
  1. Prepare text: normalize (look-alike letters), lowercase, and replace every placeholder with
     its kind: "<HANDLE_3f9a01bc>" -> "<handle>". Two copies that differ only in the contact
     must look identical.
  2. Shingles: all overlapping character pieces of length K (K=5 by default).
        "работа" -> {"работ", "аботa"...}
  3. Jaccard similarity of two shingle sets = |shared| / |all different shingles|.
        1.0 = same text, 0.0 = nothing in common.
  4. Posts with Jaccard >= threshold are linked; linked posts form a cluster (union-find, so if
     A~B and B~C then A, B, C are one cluster).
  5. cluster id = the smallest message id in the cluster.

Speed: comparing every pair is too slow, so a "prefix filter" (exact, see similar_pairs) skips
pairs that cannot reach the threshold.

Command line:
    python -m radar.nlp.dedup                     # fill duplicate_cluster_id for all messages
    python -m radar.nlp.dedup --threshold 0.8     # try another threshold
    python -m radar.nlp.dedup --report            # show the most similar pairs (to tune threshold)
"""

import argparse
import math
import re
from collections import Counter

from sqlalchemy import select
from sqlalchemy.orm import Session

from radar.config import DEDUP_SHINGLE_SIZE, DEDUP_THRESHOLD, get_db_path
from radar.db import Message, make_engine, make_session_factory
from radar.nlp.normalize import normalize

PLACEHOLDER_RE = re.compile(r"<([A-Z]+)_[0-9a-f]{8}>")


def prepare(text: str) -> str:
    text = normalize(text).lower()
    return PLACEHOLDER_RE.sub(lambda m: f"<{m.group(1).lower()}>", text)


def shingles(text: str, size: int = DEDUP_SHINGLE_SIZE) -> frozenset[str]:
    text = prepare(text)
    if len(text) <= size:
        return frozenset([text])
    return frozenset(text[i:i + size] for i in range(len(text) - size + 1))


def jaccard(a: frozenset[str], b: frozenset[str]) -> float:
    if not a and not b:
        return 1.0
    shared = len(a & b)
    return shared / (len(a) + len(b) - shared)


def similar_pairs(texts: list[str], threshold: float, size: int = DEDUP_SHINGLE_SIZE,
                  min_report: float | None = None):
    """Yield (i, j, similarity) for every pair with similarity >= threshold (or min_report).

    Comparing all pairs is too slow (5000 posts = 12 million pairs). "Prefix filter" trick, exact:
    sort the shingles of every post from rarest to most common. Two posts with Jaccard >= t must
    share at least one shingle among the first n - ceil(t*n) + 1 of each. Only posts that share
    such a "rare" shingle are compared in full.
    """
    cutoff = threshold if min_report is None else min_report
    sets = [shingles(t, size) for t in texts]
    frequency = Counter(sh for s in sets for sh in s)

    index: dict[str, list[int]] = {}  # rare shingle -> posts that have it in their prefix
    seen: set[tuple[int, int]] = set()
    for i, s in enumerate(sets):
        n = len(s)
        prefix_length = n - math.ceil(cutoff * n) + 1
        prefix = sorted(s, key=lambda sh: (frequency[sh], sh))[:prefix_length]
        for sh in prefix:
            for j in index.get(sh, []):
                if (j, i) in seen:
                    continue
                seen.add((j, i))
                # sizes must be close: Jaccard <= smaller / bigger
                if min(len(sets[j]), n) < cutoff * max(len(sets[j]), n):
                    continue
                sim = jaccard(sets[j], s)
                if sim >= cutoff:
                    yield j, i, sim
            index.setdefault(sh, []).append(i)


def cluster_texts(texts: list[str], threshold: float = DEDUP_THRESHOLD,
                  size: int = DEDUP_SHINGLE_SIZE) -> list[int]:
    """Return one cluster number per text (number = index of the first text of the cluster)."""
    parent = list(range(len(texts)))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]  # path compression
            x = parent[x]
        return x

    for i, j, _ in similar_pairs(texts, threshold, size):
        root_i, root_j = find(i), find(j)
        if root_i != root_j:
            parent[max(root_i, root_j)] = min(root_i, root_j)  # smaller index stays the root
    return [find(i) for i in range(len(texts))]


def assign_clusters(session: Session, threshold: float = DEDUP_THRESHOLD,
                    size: int = DEDUP_SHINGLE_SIZE) -> dict:
    """Compute clusters for ALL messages and store duplicate_cluster_id. Returns a summary."""
    messages = session.scalars(select(Message).order_by(Message.id)).all()
    clusters = cluster_texts([m.text_anonymized for m in messages], threshold, size)
    for message, root in zip(messages, clusters, strict=True):
        message.duplicate_cluster_id = messages[root].id
    session.commit()

    sizes = Counter(clusters)
    return {
        "messages": len(messages),
        "clusters": len(sizes),
        "messages_in_duplicate_clusters": sum(n for n in sizes.values() if n > 1),
        "largest_cluster": max(sizes.values(), default=0),
        "threshold": threshold,
        "shingle_size": size,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Find duplicate posts, fill duplicate_cluster_id.")
    parser.add_argument("--threshold", type=float, default=DEDUP_THRESHOLD)
    parser.add_argument("--shingle-size", type=int, default=DEDUP_SHINGLE_SIZE)
    parser.add_argument("--report", action="store_true",
                        help="print the most similar pairs (ids only) instead of clustering")
    args = parser.parse_args()

    session = make_session_factory(make_engine(get_db_path()))()
    if args.report:
        messages = session.scalars(select(Message).order_by(Message.id)).all()
        pairs = sorted(similar_pairs([m.text_anonymized for m in messages], args.threshold,
                                     args.shingle_size, min_report=0.3), key=lambda p: -p[2])
        for i, j, sim in pairs[:30]:
            print(f"ids {messages[i].id} and {messages[j].id}: Jaccard {sim:.2f}")
        print(f"{len(pairs)} pairs with similarity >= 0.30")
    else:
        print(assign_clusters(session, args.threshold, args.shingle_size))
    session.close()


if __name__ == "__main__":
    main()
