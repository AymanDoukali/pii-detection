"""Tests for src/pii_gateway/evaluation/metrics.py.

Covers exact-match scoring: perfect matches, misses, false positives,
duplicate spans (multiset semantics), and label mismatches at the same
offsets (which must NOT count as a match under exact matching).
"""

from pii_gateway.evaluation.metrics import Counts, score_spans


def test_perfect_match_all_true_positive():
    gold = [{"label": "EMAIL", "start": 0, "end": 5}]
    predicted = [{"label": "EMAIL", "start": 0, "end": 5}]
    results = score_spans(gold, predicted)
    assert results["EMAIL"] == Counts(tp=1, fp=0, fn=0)


def test_missed_gold_span_is_false_negative():
    gold = [{"label": "EMAIL", "start": 0, "end": 5}]
    predicted = []
    results = score_spans(gold, predicted)
    assert results["EMAIL"] == Counts(tp=0, fp=0, fn=1)


def test_extra_prediction_is_false_positive():
    gold = []
    predicted = [{"label": "EMAIL", "start": 0, "end": 5}]
    results = score_spans(gold, predicted)
    assert results["EMAIL"] == Counts(tp=0, fp=1, fn=0)


def test_offset_mismatch_does_not_count_as_match():
    """Exact matching: same label, overlapping but non-identical offsets ->
    a miss AND a false positive, not a match.
    """
    gold = [{"label": "EMAIL", "start": 0, "end": 5}]
    predicted = [{"label": "EMAIL", "start": 0, "end": 6}]
    results = score_spans(gold, predicted)
    assert results["EMAIL"] == Counts(tp=0, fp=1, fn=1)


def test_label_mismatch_at_same_offsets_does_not_count_as_match():
    gold = [{"label": "EMAIL", "start": 0, "end": 5}]
    predicted = [{"label": "GIVENNAME", "start": 0, "end": 5}]
    results = score_spans(gold, predicted)
    assert results["EMAIL"] == Counts(tp=0, fp=0, fn=1)
    assert results["GIVENNAME"] == Counts(tp=0, fp=1, fn=0)


def test_duplicate_spans_use_multiset_matching():
    """Two identical gold spans and one matching prediction -> 1 true
    positive, 1 false negative -- NOT 2 true positives from double-counting
    a single prediction against both gold spans.
    """
    gold = [
        {"label": "EMAIL", "start": 0, "end": 5},
        {"label": "EMAIL", "start": 0, "end": 5},
    ]
    predicted = [{"label": "EMAIL", "start": 0, "end": 5}]
    results = score_spans(gold, predicted)
    assert results["EMAIL"] == Counts(tp=1, fp=0, fn=1)


def test_precision_recall_f1_properties():
    counts = Counts(tp=3, fp=1, fn=1)
    assert counts.precision == 0.75
    assert counts.recall == 0.75
    assert counts.f1 == 0.75


def test_precision_recall_are_zero_not_nan_when_no_data():
    counts = Counts(tp=0, fp=0, fn=0)
    assert counts.precision == 0.0
    assert counts.recall == 0.0
    assert counts.f1 == 0.0


def test_counts_addition():
    a = Counts(tp=1, fp=2, fn=3)
    b = Counts(tp=4, fp=5, fn=6)
    assert (a + b) == Counts(tp=5, fp=7, fn=9)
