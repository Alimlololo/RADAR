"""Shortcut baselines (radar/models/shortcuts.py, decision D15). All data here is invented."""

import pytest

from radar.models.shortcuts import LengthModel, SourceModel, majority
from radar.train import open_session, train_and_evaluate

S, L, OT = "SUSPICIOUS_RECRUITMENT", "LEGITIMATE_JOB", "OTHER"


def test_majority_is_deterministic_on_ties():
    assert majority([L, S, S, L]) == L  # tie -> alphabetical, not "whichever came first"
    assert majority([OT, S, S]) == S


def test_length_model_finds_the_split_point_on_validation():
    # Invented case where length alone separates the classes: short = S, long = L.
    train_lengths = [40, 50, 60, 300, 400, 500]
    train_labels = [S, S, S, L, L, L]
    # A validation post of 65 chars is S: only threshold 300 gets all of validation right.
    model = LengthModel().fit(train_lengths, train_labels, [45, 65, 350, 450], [S, S, L, L])
    assert (model.short_label, model.long_label) == (S, L)
    assert model.threshold == 300
    assert model.val_macro_f1 > 0.5  # 2 of 3 classes present, both perfect -> 2/3
    assert model.predict([10, 1000]) == [S, L]
    assert model.suspicious_scores([10, 1000]) == [1.0, 0.0]


def test_length_model_cannot_separate_same_length_texts():
    model = LengthModel().fit([100] * 4, [S, S, L, L], [100, 100], [S, L])
    assert model.predict([100, 100]) == [L, L]  # one answer for everyone: no signal in length


def test_source_model_predicts_the_train_majority_of_each_source():
    sources = ["news", "news", "news", "news", "job_site", "job_site"]
    model = SourceModel().fit(sources, [S, S, S, OT, L, L])
    assert model.predict(["news", "job_site", "telegram_public"]) == [S, L, S]  # unseen -> overall
    assert model.suspicious_scores(["news", "job_site"]) == pytest.approx([3 / 4, 0.0])


@pytest.mark.parametrize("model", ["length", "source"])
def test_shortcut_real_run_refuses_without_100_labels(session, model):
    with pytest.raises(SystemExit, match="Only 0 real"):
        train_and_evaluate({"name": "x", "model": model}, session)


def test_shortcut_smoke_run_reports_its_rule():
    session = open_session(True)
    config = {"name": "t", "model": "length", "smoke_test": True, "seed": 1,
              "split": {"train": 0.5, "val": 0.25, "test": 0.25}}
    result = train_and_evaluate(config, session)
    session.close()
    assert result["data_kind"] == "synthetic_smoke_test"
    assert set(result["params"]) == {"threshold_chars", "shorter_than_threshold",
                                     "threshold_or_longer", "val_macro_f1"}
