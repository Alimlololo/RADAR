"""Train and evaluate one model from a YAML config; write a results JSON.

    python -m radar.train --config experiments/tfidf_real.yaml

Steps: fill duplicate clusters -> grouped split (radar/models/split.py, leakage-checked) ->
fit on train -> choose hyper-parameters and the UNCERTAIN threshold on VALIDATION -> measure on
TEST once -> save metrics.

Config keys (see experiments/*.yaml):
    name, model (rules | tfidf), seed, split {train, val, test}, output_dir,
    grid {C: [...], char_ngrams: [[2, 4], ...]}   (tfidf only)
    min_coverage                                   (tfidf: share of posts that must get an answer)
    smoke_test: true   use the invented demo CSV instead of the database. The result file then says
                       "data_kind": "synthetic_smoke_test": it only proves the code runs and is
                       NEVER a result.

Real runs refuse to start with fewer than MIN_REAL_LABELLED (100) real messages that have a final
label, or if the test split has no real labelled messages.
"""

import argparse
import itertools
import json
import tempfile
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import yaml
from sqlalchemy import select

from radar.config import PROJECT_ROOT, get_db_path
from radar.db import LABELS, Message, make_engine, make_session_factory
from radar.ingest.anonymizer import Anonymizer
from radar.ingest.csv_importer import import_csv
from radar.models import rules
from radar.models.metrics import UNCERTAIN, full_metrics, macro_f1
from radar.models.split import SPLITS, check_split, load_rows, make_split
from radar.models.tfidf import TfidfModel
from radar.nlp.dedup import assign_clusters

DEMO_CSV = PROJECT_ROOT / "data" / "synthetic" / "demo_posts.csv"
SMOKE_SALT = "smoke-test-salt-not-secret-0123456789"  # demo data only
SUSPICIOUS = "SUSPICIOUS_RECRUITMENT"
# Real runs start only from this many real messages with a final (human) label. With fewer,
# the test split holds a handful of posts and every number is noise.
MIN_REAL_LABELLED = 100


def open_session(smoke_test: bool):
    if smoke_test:
        db = Path(tempfile.mkdtemp()) / "smoke.db"
        session = make_session_factory(make_engine(db))()
        import_csv(DEMO_CSV, session, Anonymizer(SMOKE_SALT), "smoke")
        return session
    return make_session_factory(make_engine(get_db_path()))()


def labels_from_proba(proba: np.ndarray, threshold: float) -> list[str]:
    out = []
    for row in proba:
        best = int(np.argmax(row))
        out.append(LABELS[best] if row[best] >= threshold else UNCERTAIN)
    return out


def choose_threshold(proba: np.ndarray, y_true: list[str], min_coverage: float) -> float:
    """UNCERTAIN threshold on validation: best macro-F1 among thresholds that still answer at
    least `min_coverage` of the posts. Ties -> the lowest threshold (answer more often)."""
    best_threshold, best_score = 0.0, macro_f1(y_true, labels_from_proba(proba, 0.0))
    for hundredths in range(40, 96):
        threshold = hundredths / 100  # same number that is evaluated and returned
        predicted = labels_from_proba(proba, threshold)
        coverage = sum(p != UNCERTAIN for p in predicted) / len(predicted)
        score = macro_f1(y_true, predicted)
        if coverage >= min_coverage and score > best_score + 1e-9:
            best_threshold, best_score = threshold, score
    return best_threshold


def run_rules(texts_by_split, labels_by_split, config):
    def predict(texts):
        results = [rules.classify(t) for t in texts]
        return [r.label for r in results], [r.score / rules.MAX_SCORE for r in results]

    return predict, {"suspicious_score_threshold": rules.SUSPICIOUS_SCORE}, {}


def run_tfidf(texts_by_split, labels_by_split, config):
    grid = config.get("grid", {"C": [0.5, 2, 8], "char_ngrams": [[2, 4], [2, 5]]})
    seed = config.get("seed", 42)
    best = None
    for C, ngrams in itertools.product(grid["C"], grid["char_ngrams"]):
        model = TfidfModel(C=C, char_ngrams=tuple(ngrams), seed=seed)
        model.fit(texts_by_split["train"], labels_by_split["train"])
        score = macro_f1(labels_by_split["val"], labels_from_proba(
            model.predict_proba(texts_by_split["val"]), 0.0))
        if best is None or score > best[0] + 1e-9:  # grid order = simplest first, ties keep it
            best = (score, C, ngrams, model)
    val_score, C, ngrams, model = best
    threshold = choose_threshold(model.predict_proba(texts_by_split["val"]),
                                 labels_by_split["val"], config.get("min_coverage", 0.8))

    def predict(texts):
        proba = model.predict_proba(texts)
        return labels_from_proba(proba, threshold), proba[:, LABELS.index(SUSPICIOUS)].tolist()

    params = {"C": C, "char_ngrams": list(ngrams), "uncertain_threshold": threshold,
              "val_macro_f1_before_threshold": round(val_score, 4), "grid": grid}
    return predict, params, {}


def train_and_evaluate(config: dict, session) -> dict:
    smoke = bool(config.get("smoke_test"))
    summary = assign_clusters(session)
    rows = load_rows(session)
    if smoke:  # pretend the demo posts are real, only so that val/test are not empty
        rows = [replace(r, is_synthetic=False) for r in rows]
    real_labelled = sum(1 for r in rows if r.label and not r.is_synthetic)
    if not smoke and real_labelled < MIN_REAL_LABELLED:
        raise SystemExit(f"Only {real_labelled} real messages have a final label; real runs need "
                         f"at least {MIN_REAL_LABELLED}. Annotate more first "
                         "(python -m radar.gate shows the counts).")
    fractions = config.get("split", {"train": 0.7, "val": 0.15, "test": 0.15})
    assignment = make_split(rows, seed=config.get("seed", 42), fractions=fractions)
    check_split(rows, assignment)

    messages = {m.id: m for m in session.scalars(select(Message))}
    ids = {s: [i for i, sp in assignment.items() if sp == s] for s in SPLITS}
    if not smoke and not any(not messages[i].is_synthetic for i in ids["test"]):
        raise SystemExit("No real labelled messages in the test split: collect and annotate "
                         "real data first (python -m radar.gate shows the counts).")
    if not ids["val"] or not ids["test"] or not ids["train"]:
        raise SystemExit(f"A split is empty: { {s: len(v) for s, v in ids.items()} }")

    texts = {s: [messages[i].text_anonymized for i in ids[s]] for s in SPLITS}
    labels = {s: [next(r.label for r in rows if r.id == i) for i in ids[s]] for s in SPLITS}

    runner = {"rules": run_rules, "tfidf": run_tfidf}[config["model"]]
    predict, params, _ = runner(texts, labels, config)

    started = time.perf_counter()
    predicted, scores = predict(texts["test"])
    latency_ms = (time.perf_counter() - started) * 1000 / len(texts["test"])

    languages = [messages[i].language for i in ids["test"]]
    metrics = full_metrics(labels["test"], predicted, scores, languages, latency_ms)
    val_predicted, _ = predict(texts["val"])

    return {
        "name": config["name"],
        "model": config["model"],
        "data_kind": "synthetic_smoke_test" if smoke else "real",
        **({"note": "Code check on invented demo posts. NOT a result; never quote these numbers."}
           if smoke else {}),
        "dataset_versions": sorted({messages[i].dataset_version for s in SPLITS for i in ids[s]}),
        "seed": config.get("seed", 42),
        "dedup": summary,
        "split_sizes": {s: len(ids[s]) for s in SPLITS},
        "synthetic_in_train": sum(messages[i].is_synthetic for i in ids["train"]),
        "excluded_synthetic_copies_of_heldout": sum(1 for v in assignment.values()
                                                     if v == "excluded"),
        "params": params,
        "val": {"macro_f1": round(macro_f1(labels["val"], val_predicted), 4)},
        "test": metrics,
        "misclassified_test_ids": [i for i, t, p in zip(ids["test"], labels["test"], predicted,
                                                        strict=True) if t != p][:20],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Train and evaluate one model.")
    parser.add_argument("--config", type=Path, required=True)
    args = parser.parse_args()
    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))

    session = open_session(bool(config.get("smoke_test")))
    result = train_and_evaluate(config, session)
    session.close()

    out_dir = PROJECT_ROOT / config.get("output_dir", "experiments/results")
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{config['name']}.json"
    out_path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"{result['data_kind']}: split={result['split_sizes']} -> {out_path}")


if __name__ == "__main__":
    main()
