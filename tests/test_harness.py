"""Tests for src/pii_gateway/evaluation/harness.py.

Includes the "dummy model" smoke test that satisfies the tracker's Week 1
exit criterion: "harness runs end-to-end on a dummy model." The dummy model
is a trivial regex EMAIL detector -- not meant to be good, just to prove the
harness's predict -> match -> aggregate -> report pipeline works with a real
(if simplistic) predictor rather than only hand-built span lists.
"""

import re

from pii_gateway.evaluation.harness import EvaluationReport, evaluate

# A deliberately simple email pattern -- good enough to find the obviously
# email-shaped strings in the test examples below, not a production-grade
# email regex. re.finditer() returns all non-overlapping matches with their
# character positions, which is exactly what we need to build span dicts.
_EMAIL_PATTERN = re.compile(r"[\w.+-]+@[\w-]+\.[\w.-]+")


def regex_email_predictor(text: str) -> list[dict]:
    """The Week 1 "dummy model": finds EMAIL-shaped substrings via regex.

    Args:
        text: raw input text.

    Returns:
        A list of predicted spans, one per regex match, all labeled EMAIL.
    """
    return [
        {"label": "EMAIL", "start": match.start(), "end": match.end()}
        for match in _EMAIL_PATTERN.finditer(text)
    ]


def test_dummy_model_runs_end_to_end():
    """The Week 1 exit criterion: the harness runs on a dummy model without
    crashing and produces a sane report.
    """
    examples = [
        {
            "text": "Contact: a@b.fr for details.",
            "gold_spans": [{"label": "EMAIL", "start": 9, "end": 15}],
        },
        {
            "text": "No PII in this sentence at all.",
            "gold_spans": [],
        },
        {
            "text": "M. Dupont, joignable au 06 12 34 56 78.",
            "gold_spans": [{"label": "TELEPHONENUM", "start": 24, "end": 38}],
        },
    ]

    report = evaluate(regex_email_predictor, examples)

    assert isinstance(report, EvaluationReport)
    # The regex predictor should have found the one real email exactly.
    assert report.per_category["EMAIL"].tp == 1
    assert report.per_category["EMAIL"].fp == 0
    # It has no way to find the phone number (not an email), so that's a
    # false negative under TELEPHONENUM -- expected, not a bug.
    assert report.per_category["TELEPHONENUM"].fn == 1


def test_global_recall_is_micro_averaged_across_categories():
    """global_recall must be tp / (tp + fn) summed across ALL categories,
    not an average of per-category recalls (which would weight categories
    unevenly by their example count).
    """
    examples = [
        {
            "text": "a@b.fr",
            "gold_spans": [{"label": "EMAIL", "start": 0, "end": 6}],
        },
        {
            "text": "no email here",
            "gold_spans": [{"label": "TELEPHONENUM", "start": 0, "end": 2}],
        },
    ]
    report = evaluate(regex_email_predictor, examples)

    # 1 true positive (EMAIL) + 1 false negative (TELEPHONENUM, the regex
    # predictor can never find) -- global recall = 1 / (1 + 1) = 0.5.
    assert report.global_recall == 0.5


def test_per_tier_aggregation():
    """EMAIL and TELEPHONENUM are both Tier 1 -- their counts should be
    summed together under per_tier[1].
    """
    examples = [
        {
            "text": "a@b.fr",
            "gold_spans": [{"label": "EMAIL", "start": 0, "end": 6}],
        },
    ]
    report = evaluate(regex_email_predictor, examples)

    assert report.per_tier[1].tp == 1


def test_empty_examples_produce_empty_report():
    report = evaluate(regex_email_predictor, [])
    assert report.per_category == {}
    assert report.global_recall == 0.0
