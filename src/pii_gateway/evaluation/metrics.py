"""Span-matching and precision/recall/F1 computation for PII detection eval.

Spans are plain dicts shaped like `privacy_mask` entries elsewhere in this
repo: at minimum `{"label": str, "start": int, "end": int}`. Matching is
exact: a predicted span counts as a true positive only if some gold span has
the identical label, start, and end (see decisions made this session --
overlap-based matching may replace this later if exact-match proves too
harsh against real model output).
"""

from collections import Counter
from dataclasses import dataclass


def _span_key(span: dict) -> tuple:
    """Reduce a span dict to the (label, start, end) tuple used for matching.

    Only these three fields matter for exact-match scoring -- other fields a
    span might carry (e.g. "value") are ignored here.
    """
    return (span["label"], span["start"], span["end"])


@dataclass
class Counts:
    """True/false positive/negative counts for one category (or their sum
    across several categories, e.g. a whole tier).
    """

    tp: int = 0
    fp: int = 0
    fn: int = 0

    def __add__(self, other: "Counts") -> "Counts":
        return Counts(self.tp + other.tp, self.fp + other.fp, self.fn + other.fn)

    @property
    def precision(self) -> float:
        """tp / (tp + fp). Returns 0.0 (not NaN) when there were no
        predictions at all, so callers can always treat this as a number.
        """
        denominator = self.tp + self.fp
        return self.tp / denominator if denominator else 0.0

    @property
    def recall(self) -> float:
        """tp / (tp + fn). Returns 0.0 when there were no gold spans."""
        denominator = self.tp + self.fn
        return self.tp / denominator if denominator else 0.0

    @property
    def f1(self) -> float:
        """Harmonic mean of precision and recall. 0.0 if both are 0."""
        p, r = self.precision, self.recall
        return 2 * p * r / (p + r) if (p + r) else 0.0


def score_spans(gold_spans: list[dict], predicted_spans: list[dict]) -> dict[str, Counts]:
    """Score one example's predictions against its gold spans, per category.

    Uses multiset (Counter) comparison rather than naive set membership, so
    duplicate spans are handled correctly: if gold has the same span twice
    and predicted has it once, that's 1 true positive and 1 false negative,
    not 2 true positives from one prediction matching twice.

    Args:
        gold_spans: the ground-truth spans for one example.
        predicted_spans: the predictor's output for the same example.

    Returns:
        A dict mapping category label -> Counts, covering every label that
        appears in either gold_spans or predicted_spans.
    """
    gold_by_label: dict[str, Counter] = {}
    predicted_by_label: dict[str, Counter] = {}

    for span in gold_spans:
        gold_by_label.setdefault(span["label"], Counter())[_span_key(span)] += 1
    for span in predicted_spans:
        predicted_by_label.setdefault(span["label"], Counter())[_span_key(span)] += 1

    all_labels = set(gold_by_label) | set(predicted_by_label)
    results: dict[str, Counts] = {}

    for label in all_labels:
        gold_counter = gold_by_label.get(label, Counter())
        predicted_counter = predicted_by_label.get(label, Counter())

        # (a & b) on two Counters keeps, for each key, the SMALLER of the
        # two counts -- exactly the "how many actually matched" quantity we
        # want for true positives under multiset semantics.
        matched = gold_counter & predicted_counter
        tp = sum(matched.values())
        fn = sum(gold_counter.values()) - tp
        fp = sum(predicted_counter.values()) - tp

        results[label] = Counts(tp=tp, fp=fp, fn=fn)

    return results
