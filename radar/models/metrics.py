"""Metrics for the three models (research plan, section 7).

Predictions may contain "UNCERTAIN": it is never a correct answer, so an UNCERTAIN prediction of a
true SUSPICIOUS post counts as a miss (lower recall), and "coverage" says how many posts got an
answer at all.
"""

import numpy as np
from sklearn.metrics import f1_score, precision_recall_curve, precision_recall_fscore_support

from radar.db import LABELS

UNCERTAIN = "UNCERTAIN"
SUSPICIOUS = "SUSPICIOUS_RECRUITMENT"
LEGIT = "LEGITIMATE_JOB"
# Below this many true suspicious posts a per-language number is only a rough indication.
MIN_N_FOR_RELIABLE = 30


def macro_f1(y_true, y_pred) -> float:
    return float(f1_score(y_true, y_pred, labels=list(LABELS), average="macro", zero_division=0))


def suspicious_f1(y_true, y_pred) -> float:
    return float(f1_score(y_true, y_pred, labels=[SUSPICIOUS], average="macro", zero_division=0))


def bootstrap_ci(y_true, y_pred, metric, n_resamples: int = 1000, seed: int = 42):
    """95% confidence interval: recompute the metric on 1000 random re-draws of the test set."""
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    if len(y_true) < 2:
        return None
    rng = np.random.default_rng(seed)
    values = []
    for _ in range(n_resamples):
        idx = rng.integers(0, len(y_true), len(y_true))
        values.append(metric(y_true[idx], y_pred[idx]))
    low, high = np.percentile(values, [2.5, 97.5])
    return [round(float(low), 4), round(float(high), 4)]


def basic_metrics(y_true: list[str], y_pred: list[str]) -> dict:
    """Everything except the confidence interval and PR curve; used per language too."""
    n = len(y_true)
    p, r, f, support = precision_recall_fscore_support(
        y_true, y_pred, labels=list(LABELS), zero_division=0)
    per_class = {
        label: {"precision": round(float(p[i]), 4), "recall": round(float(r[i]), 4),
                "f1": round(float(f[i]), 4), "support": int(support[i])}
        for i, label in enumerate(LABELS)
    }
    columns = [*LABELS, UNCERTAIN]
    confusion = {t: {c: 0 for c in columns} for t in LABELS}
    for t, pr in zip(y_true, y_pred, strict=True):
        confusion[t][pr] += 1
    n_legit = sum(1 for t in y_true if t == LEGIT)
    false_alarms = sum(1 for t, pr in zip(y_true, y_pred, strict=True)
                       if t == LEGIT and pr == SUSPICIOUS)
    return {
        "n": n,
        "n_suspicious": int(support[LABELS.index(SUSPICIOUS)]),
        "macro_f1": round(macro_f1(y_true, y_pred), 4) if n else None,
        "suspicious_f1": per_class[SUSPICIOUS]["f1"] if n else None,
        "per_class": per_class,
        "confusion_matrix": {"rows_true": list(LABELS), "columns_predicted": columns,
                             "counts": confusion},
        "fpr_on_legitimate_jobs": round(false_alarms / n_legit, 4) if n_legit else None,
        "coverage": round(sum(pr != UNCERTAIN for pr in y_pred) / n, 4) if n else None,
    }


def full_metrics(y_true, y_pred, suspicious_scores, languages, latency_ms: float) -> dict:
    result = basic_metrics(y_true, y_pred)
    result["suspicious_f1_ci95"] = bootstrap_ci(y_true, y_pred, suspicious_f1)
    result["macro_f1_ci95"] = bootstrap_ci(y_true, y_pred, macro_f1)
    result["latency_ms_per_message"] = round(latency_ms, 3)

    by_language = {}
    for language in sorted(set(languages)):
        idx = [i for i, lang in enumerate(languages) if lang == language]
        part = basic_metrics([y_true[i] for i in idx], [y_pred[i] for i in idx])
        by_language[language] = {
            "n": part["n"], "n_suspicious": part["n_suspicious"],
            "macro_f1": part["macro_f1"], "suspicious_f1": part["suspicious_f1"],
            "fpr_on_legitimate_jobs": part["fpr_on_legitimate_jobs"],
            "indicative_only": part["n_suspicious"] < MIN_N_FOR_RELIABLE,
        }
    result["by_language"] = by_language

    is_susp = [t == SUSPICIOUS for t in y_true]
    if any(is_susp) and not all(is_susp):
        precision, recall, thresholds = precision_recall_curve(is_susp, suspicious_scores)
        result["pr_curve_suspicious"] = {
            "precision": [round(float(x), 4) for x in precision],
            "recall": [round(float(x), 4) for x in recall],
            "thresholds": [round(float(x), 4) for x in thresholds],
        }
    return result
