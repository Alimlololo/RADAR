import json

import pytest

from radar.models.metrics import basic_metrics, bootstrap_ci, suspicious_f1
from radar.train import choose_threshold, labels_from_proba, open_session, train_and_evaluate

S, L, OT = "SUSPICIOUS_RECRUITMENT", "LEGITIMATE_JOB", "OTHER"


def test_metrics_by_hand():
    y_true = [S, S, S, L, L, OT]
    y_pred = [S, S, "UNCERTAIN", S, L, OT]
    m = basic_metrics(y_true, y_pred)
    assert m["per_class"][S]["precision"] == pytest.approx(2 / 3, abs=1e-4)
    assert m["per_class"][S]["recall"] == pytest.approx(2 / 3, abs=1e-4)
    assert m["suspicious_f1"] == pytest.approx(2 / 3, abs=1e-4)
    assert m["fpr_on_legitimate_jobs"] == 0.5          # 1 of 2 legitimate posts flagged
    assert m["coverage"] == pytest.approx(5 / 6, abs=1e-4)
    assert m["confusion_matrix"]["counts"][S]["UNCERTAIN"] == 1


def test_bootstrap_ci_contains_point_estimate_and_is_reproducible():
    y_true = [S] * 20 + [L] * 20
    y_pred = [S] * 17 + [L] * 3 + [L] * 18 + [S] * 2
    ci = bootstrap_ci(y_true, y_pred, suspicious_f1)
    assert ci == bootstrap_ci(y_true, y_pred, suspicious_f1)
    assert ci[0] <= suspicious_f1(y_true, y_pred) <= ci[1]


def test_uncertain_threshold():
    import numpy as np
    proba = np.array([[0.9, 0.05, 0.05], [0.5, 0.3, 0.2]])
    assert labels_from_proba(proba, 0.6) == [S, "UNCERTAIN"]
    # on validation the low-confidence wrong answer is removed by a higher threshold
    proba = np.array([[0.9, 0.05, 0.05]] * 5 + [[0.44, 0.4, 0.16]] * 2 + [[0.05, 0.9, 0.05]] * 5)
    y_true = [S] * 5 + [L, L] + [L] * 5
    assert choose_threshold(proba, y_true, min_coverage=0.8) > 0.44


@pytest.mark.parametrize("model", ["rules", "tfidf"])
def test_smoke_run_is_marked_and_split_is_clean(model):
    config = {"name": f"t_{model}", "model": model, "smoke_test": True, "seed": 1,
              "split": {"train": 0.5, "val": 0.25, "test": 0.25}, "min_coverage": 0.5,
              "grid": {"C": [1], "char_ngrams": [[2, 4]]}}
    session = open_session(True)
    result = train_and_evaluate(config, session)
    session.close()
    assert result["data_kind"] == "synthetic_smoke_test"
    assert "NOT a result" in result["note"]
    assert sum(result["split_sizes"].values()) == 20
    json.dumps(result)  # must be serialisable


def test_real_run_refuses_without_real_data(session, anonymizer, monkeypatch):
    from radar.ingest.csv_importer import import_csv
    from tests.conftest import DEMO_CSV
    import_csv(DEMO_CSV, session, anonymizer, dataset_version="demo")  # synthetic only
    with pytest.raises(SystemExit, match="Only 0 real|[Nn]o real|empty"):
        train_and_evaluate({"name": "x", "model": "rules"}, session)


def test_real_run_needs_100_real_labelled(session):
    from radar.db import Message
    for i in range(99):
        session.add(Message(text_anonymized=f"post {i}", language="ru", source_type="news",
                            source_id=f"SRC_{i}", is_synthetic=False, dataset_version="t",
                            content_hash=f"h{i}", final_label="LEGITIMATE_JOB"))
    session.commit()
    with pytest.raises(SystemExit, match="Only 99 real .* at least 100"):
        train_and_evaluate({"name": "x", "model": "rules"}, session)
