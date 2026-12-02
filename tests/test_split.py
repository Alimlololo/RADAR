import random
from collections import Counter

import pytest

from radar.models.split import Row, check_split, make_split


def random_rows(seed=0, n=400):
    rng = random.Random(seed)
    rows = []
    for i in range(n):
        synthetic = rng.random() < 0.2
        rows.append(Row(
            id=i,
            cluster=rng.randrange(n // 3),  # many clusters hold several messages
            source_id=f"SRC_{rng.randrange(40)}",
            label=rng.choice(["SUSPICIOUS_RECRUITMENT", "LEGITIMATE_JOB", "OTHER"]),
            is_synthetic=synthetic,
        ))
    return rows


@pytest.mark.parametrize("seed", range(5))
def test_no_cluster_in_two_splits_and_synthetic_only_in_train(seed):
    rows = random_rows(seed)
    assignment = make_split(rows, seed=seed)
    check_split(rows, assignment)  # raises if a rule is broken
    by_id = {r.id: r for r in rows}
    for message_id, split in assignment.items():
        if by_id[message_id].is_synthetic:
            assert split in ("train", "excluded")


def test_checker_fails_when_cluster_is_split():
    rows = [Row(1, 7, "A", "OTHER", False), Row(2, 7, "B", "OTHER", False)]
    with pytest.raises(AssertionError, match="duplicate cluster 7"):
        check_split(rows, {1: "train", 2: "test"})


def test_checker_fails_when_synthetic_in_test():
    rows = [Row(1, 1, "A", "OTHER", True)]
    with pytest.raises(AssertionError, match="synthetic"):
        check_split(rows, {1: "test"})


def test_synthetic_copy_of_a_test_post_is_excluded():
    rows = [Row(i, i, f"S{i}", "OTHER", False) for i in range(20)]
    assignment = make_split(rows)
    test_id = next(i for i, s in assignment.items() if s == "test")
    rows.append(Row(100, test_id, "SYN", "OTHER", True))  # same cluster as a test post
    rows.append(Row(101, 999, "SYN", "OTHER", True))      # unrelated synthetic post
    assignment = make_split(rows)
    assert assignment[100] == "excluded"
    assert assignment[101] == "train"


def test_unlabelled_messages_are_left_out():
    rows = [Row(1, 1, "A", None, False), Row(2, 2, "B", "OTHER", False)]
    assert set(make_split(rows)) == {2}


def test_sizes_are_close_to_70_15_15_and_classes_balanced():
    rows = [Row(i, i, f"S{i % 50}", ["SUSPICIOUS_RECRUITMENT", "LEGITIMATE_JOB"][i % 2], False)
            for i in range(1000)]
    assignment = make_split(rows)
    check_split(rows, assignment)
    sizes = Counter(assignment.values())
    assert 650 <= sizes["train"] <= 750 and 120 <= sizes["val"] <= 180
    test_labels = Counter(rows[i].label for i, s in assignment.items() if s == "test")
    assert abs(test_labels["SUSPICIOUS_RECRUITMENT"] - test_labels["LEGITIMATE_JOB"]) <= 10


def test_small_sources_stay_together_big_source_does_not_glue_everything():
    rows = [Row(i, i, "BIG", "LEGITIMATE_JOB", False) for i in range(100)]  # one big job site
    rows += [Row(100 + i, 100 + i, "CH1", "SUSPICIOUS_RECRUITMENT", False) for i in range(5)]
    assignment = make_split(rows)
    assert len({assignment[100 + i] for i in range(5)}) == 1  # small channel together
    assert len({assignment[i] for i in range(100)}) > 1       # big site is still divided


def test_same_seed_same_split():
    rows = random_rows(3)
    assert make_split(rows, seed=1) == make_split(rows, seed=1)
