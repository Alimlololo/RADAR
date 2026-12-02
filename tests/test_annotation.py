import pytest
from sqlalchemy import select

from radar.annotation_stats import cohen_kappa, compute_stats
from radar.db import Message
from radar.ingest.labelstudio_import import apply_annotations, parse_export

S, L, OT = "SUSPICIOUS_RECRUITMENT", "LEGITIMATE_JOB", "OTHER"

# (annotator 1, annotator 2) pairs, counted by hand:
#   agree 15 of 20 = 0.75; chance = (8*7 + 6*7 + 6*6) / 400 = 0.335
#   kappa = (0.75 - 0.335) / (1 - 0.335) = 0.62406
PAIRS = ([(S, S)] * 6 + [(S, L)] + [(S, OT)] + [(L, L)] * 5 + [(L, OT)]
         + [(OT, OT)] * 4 + [(OT, S)] + [(OT, L)])


def test_kappa_hand_computed():
    a, b = zip(*PAIRS, strict=True)
    assert len(PAIRS) == 20
    assert cohen_kappa(list(a), list(b)) == pytest.approx(0.62406, abs=1e-4)


def test_kappa_two_classes_simple():
    a = [S] * 5 + [L] * 5
    b = [S] * 4 + [L] * 5 + [S]  # agree 8/10, chance 0.5 -> kappa 0.6
    assert cohen_kappa(a, b) == pytest.approx(0.6)


def test_kappa_perfect_and_undefined():
    assert cohen_kappa([S, L, OT], [S, L, OT]) == 1.0
    assert cohen_kappa([S, S], [S, S]) is None
    assert cohen_kappa([], []) is None


def annotation(user, label, cancelled=False):
    return {"completed_by": user, "was_cancelled": cancelled,
            "result": [{"type": "choices", "from_name": "label", "value": {"choices": [label]}}]}


def test_parse_export_with_adjudicator():
    tasks = [
        {"data": {"radar_id": 1}, "annotations": [annotation(5, S), annotation(7, S)]},
        {"data": {"radar_id": 2}, "annotations": [annotation(5, S), annotation(7, L),
                                                  annotation(9, L)]},
        {"data": {"radar_id": 3}, "annotations": [annotation(5, OT), annotation(7, L)]},
        {"data": {"radar_id": 4}, "annotations": [annotation(5, OT), annotation(7, OT, True)]},
    ]
    parsed = parse_export(tasks, adjudicator=9)
    assert parsed[1] == {"annotator_1": S, "annotator_2": S, "final_label": S}
    assert parsed[2] == {"annotator_1": S, "annotator_2": L, "final_label": L}  # adjudicated
    assert parsed[3]["final_label"] is None                                     # still disputed
    assert parsed[4] == {"annotator_1": OT, "annotator_2": None, "final_label": None}


def test_three_annotators_without_adjudicator_is_an_error():
    tasks = [{"data": {"radar_id": 1},
              "annotations": [annotation(1, S), annotation(2, S), annotation(3, S)]}]
    with pytest.raises(ValueError, match="adjudicator"):
        parse_export(tasks)


def make_messages(session, n, language="ru", synthetic=False):
    for i in range(n):
        session.add(Message(text_anonymized=f"text {language} {i} {synthetic}", language=language,
                            source_type="synthetic" if synthetic else "news", source_id="SRC_x",
                            is_synthetic=synthetic, dataset_version="t",
                            content_hash=f"h{language}{i}{synthetic}"))
    session.commit()


def test_import_and_stats_roundtrip(session):
    make_messages(session, 20)
    make_messages(session, 3, synthetic=True)
    ids = session.scalars(select(Message.id).where(Message.is_synthetic.is_(False))).all()
    tasks = [{"data": {"radar_id": mid},
              "annotations": [annotation(1, a), annotation(2, b)]}
             for mid, (a, b) in zip(ids, PAIRS, strict=True)]
    summary = apply_annotations(session, parse_export(tasks))
    assert summary["updated"] == 20 and summary["disagreements_without_final"] == 5

    stats = compute_stats(session)
    assert stats["annotated_by_both"] == 20  # synthetic ones are not counted
    assert stats["cohen_kappa"] == pytest.approx(0.6241, abs=1e-4)
    assert stats["percent_agreement"] == 75.0
    assert stats["with_final_label"] == 15
    assert stats["class_distribution_final"] == {S: 6, L: 5, OT: 4}
    assert stats["language_distribution_final"] == {"ru": 15}
    assert stats["annotator_confusion"][S][L] == 1


def test_unanswered_tasks_do_not_wipe_existing_labels(session):
    make_messages(session, 2)
    first, second = session.scalars(select(Message).order_by(Message.id)).all()
    apply_annotations(session, parse_export([
        {"data": {"radar_id": first.id}, "annotations": [annotation(1, S), annotation(2, S)]}]))
    # A later export of the same project: task 1 shows up again, but without answers.
    parsed = parse_export([{"data": {"radar_id": first.id}, "annotations": []},
                           {"data": {"radar_id": second.id},
                            "annotations": [annotation(1, L), annotation(2, L)]}])
    assert list(parsed) == [second.id]
    apply_annotations(session, parsed)
    assert first.final_label == S and second.final_label == L
