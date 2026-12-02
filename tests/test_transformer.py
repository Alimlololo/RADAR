"""Model C (radar/models/transformer.py). The fast tests need no torch; the slow one trains
XLM-R for one epoch on the invented demo posts (pytest -m slow, needs pip install -e ".[ml]")."""

import importlib.util

import pytest

from radar.models.transformer import class_weights, prepare
from radar.train import open_session, train_and_evaluate

S, L, OT = "SUSPICIOUS_RECRUITMENT", "LEGITIMATE_JOB", "OTHER"
HAS_ML = all(importlib.util.find_spec(m) for m in ("torch", "transformers"))
SMOKE = {"name": "t_xlmr", "model": "xlmr", "smoke_test": True, "seed": 1,
         "split": {"train": 0.5, "val": 0.25, "test": 0.25}, "min_coverage": 0.5,
         "max_length": 32, "max_epochs": 1, "batch_size": 4}


def test_placeholders_become_their_kind_and_case_is_kept():
    text = "Пиши <HANDLE_3f9a01bc>, Kaspi карта, тел <PHONE_77d0e412>"
    assert prepare(text) == "Пиши <handle>, Kaspi карта, тел <phone>"


def test_class_weights_make_rare_classes_count_more():
    weights = class_weights([S] * 6 + [L] * 3 + [OT] * 3)  # LABELS order: S, L, OT
    assert weights == pytest.approx([12 / 18, 12 / 9, 12 / 9])
    assert class_weights([S, S, L])[2] == 0.0  # a class absent from train


@pytest.mark.skipif(HAS_ML, reason="only meaningful when torch/transformers are NOT installed")
def test_missing_ml_extra_gives_an_install_hint():
    session = open_session(True)
    with pytest.raises(SystemExit, match=r'pip install -e "\.\[ml\]"'):
        train_and_evaluate(SMOKE, session)
    session.close()


@pytest.mark.slow
@pytest.mark.skipif(not HAS_ML, reason='needs pip install -e ".[ml]"')
def test_xlmr_smoke_run_on_demo_posts():
    session = open_session(True)
    result = train_and_evaluate(SMOKE, session)
    session.close()
    assert result["data_kind"] == "synthetic_smoke_test"
    assert result["params"]["best_epoch"] == 1 and len(result["params"]["history"]) == 1
    assert sum(result["split_sizes"].values()) == 20
