"""Model B: TF-IDF + logistic regression.

TF-IDF turns a text into numbers: every word (and every group of 2-5 letters, which survives
typos and Kazakh endings) gets a weight = how often it is in THIS post x how rare it is in ALL
posts. Logistic regression then learns one weight per feature and turns the sum into class
probabilities. `class_weight="balanced"` makes rare classes count more. Probabilities are
calibrated (sigmoid, 3-fold on the train set) so that "0.8" really means about 80%.

Texts are prepared like in dedup: normalized, lower-cased, and every placeholder reduced to its
kind (`<HANDLE_3f9a01bc>` -> `<handle>`), so the model cannot memorise a particular account.
"""

import numpy as np
from sklearn.calibration import CalibratedClassifierCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import FeatureUnion, Pipeline

from radar.db import LABELS
from radar.nlp.dedup import prepare


class TfidfModel:
    def __init__(self, C: float = 1.0, char_ngrams: tuple[int, int] = (2, 5), seed: int = 42):
        self.C = C
        self.char_ngrams = tuple(char_ngrams)
        self.seed = seed
        self.model = None

    def _pipeline(self) -> Pipeline:
        features = FeatureUnion([
            ("word", TfidfVectorizer(analyzer="word", ngram_range=(1, 2), sublinear_tf=True,
                                     token_pattern=r"(?u)\b\w+\b")),
            ("char", TfidfVectorizer(analyzer="char_wb", ngram_range=self.char_ngrams,
                                     sublinear_tf=True)),
        ])
        classifier = LogisticRegression(C=self.C, class_weight="balanced", max_iter=2000,
                                        random_state=self.seed)
        return Pipeline([("features", features), ("clf", classifier)])

    def fit(self, texts: list[str], labels: list[str]) -> "TfidfModel":
        prepared = [prepare(t) for t in texts]
        smallest_class = min(labels.count(c) for c in set(labels))
        folds = min(3, smallest_class)
        if folds >= 2:
            self.model = CalibratedClassifierCV(self._pipeline(), method="sigmoid", cv=folds)
        else:  # too few examples to calibrate (only happens in tiny smoke tests)
            self.model = self._pipeline()
        self.model.fit(prepared, labels)
        return self

    def predict_proba(self, texts: list[str]) -> np.ndarray:
        """Probabilities, one column per label in the order of radar.db.LABELS."""
        raw = self.model.predict_proba([prepare(t) for t in texts])
        out = np.zeros((len(texts), len(LABELS)))
        for column, label in enumerate(self.model.classes_):
            out[:, LABELS.index(label)] = raw[:, column]
        return out
