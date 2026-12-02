"""Shortcut baselines: "stupid" models that look at ONE property which should NOT decide the class.

    LengthModel  - only the length of the text (number of characters)
    SourceModel  - only the source type (news / job_site / telegram_public / ...)

Why: our suspicious posts come mostly from news quotes (short) and legitimate ones from job sites
(long, formatted). A model could learn "short = suspicious" or "from a job site = legitimate"
instead of the meaning. If one of these shortcut models scores almost as well as TF-IDF on the
same test set, the dataset is separable by source, and a high TF-IDF score does not show that the
model understands the text (docs/DECISIONS.md, D15).

Both models are deliberately tiny so that every prediction can be explained in one sentence.
"""

from collections import Counter

from radar.models.metrics import SUSPICIOUS, macro_f1


def majority(labels: list[str]) -> str:
    """Most frequent label; ties -> alphabetical order, so the result never depends on luck."""
    counts = Counter(labels)
    return min(counts, key=lambda label: (-counts[label], label))


def suspicious_share(labels: list[str]) -> float:
    return sum(label == SUSPICIOUS for label in labels) / len(labels) if labels else 0.0


class LengthModel:
    """Text shorter than `threshold` -> the most frequent TRAIN class among short texts;
    otherwise -> the most frequent TRAIN class among long texts.
    The threshold is the one with the best macro-F1 on VALIDATION (ties -> the smaller one)."""

    def fit(self, train_lengths: list[int], train_labels: list[str],
            val_lengths: list[int], val_labels: list[str]) -> "LengthModel":
        self.fallback = majority(train_labels)
        best = None
        for threshold in sorted(set(train_lengths)):
            self._set_sides(threshold, train_lengths, train_labels)
            score = macro_f1(val_labels, self.predict(val_lengths))
            if best is None or score > best[0] + 1e-9:
                best = (score, threshold)
        self.val_macro_f1, self.threshold = best
        self._set_sides(self.threshold, train_lengths, train_labels)
        return self

    def _set_sides(self, threshold, lengths, labels) -> None:
        short = [label for n, label in zip(lengths, labels, strict=True) if n < threshold]
        long = [label for n, label in zip(lengths, labels, strict=True) if n >= threshold]
        self.threshold = threshold
        self.short_label = majority(short) if short else self.fallback
        self.long_label = majority(long) if long else self.fallback
        self.short_score, self.long_score = suspicious_share(short), suspicious_share(long)

    def predict(self, lengths: list[int]) -> list[str]:
        return [self.short_label if n < self.threshold else self.long_label for n in lengths]

    def suspicious_scores(self, lengths: list[int]) -> list[float]:
        """Share of suspicious TRAIN posts on the same side of the threshold (for the PR curve)."""
        return [self.short_score if n < self.threshold else self.long_score for n in lengths]


class SourceModel:
    """Each source type -> the most frequent TRAIN class of that source type.
    A source type never seen in train -> the most frequent TRAIN class overall."""

    def fit(self, train_sources: list[str], train_labels: list[str]) -> "SourceModel":
        self.fallback = majority(train_labels)
        self.fallback_score = suspicious_share(train_labels)
        by_source: dict[str, list[str]] = {}
        for source, label in zip(train_sources, train_labels, strict=True):
            by_source.setdefault(source, []).append(label)
        self.label_of = {s: majority(labels) for s, labels in by_source.items()}
        self.score_of = {s: suspicious_share(labels) for s, labels in by_source.items()}
        return self

    def predict(self, sources: list[str]) -> list[str]:
        return [self.label_of.get(s, self.fallback) for s in sources]

    def suspicious_scores(self, sources: list[str]) -> list[float]:
        return [self.score_of.get(s, self.fallback_score) for s in sources]
