"""Tests for src/pii_gateway/data/openpii1m.py.

Focused entirely on replace_socialnum_spans(), the offset-shifting logic --
this is the correctness-critical piece: getting it wrong wouldn't just break
SOCIALNUM, it would silently corrupt every other label in an affected row.
Uses synthetic rows rather than the real dataset, so these tests don't
require a network call or the multi-GB download.
"""

import random

from pii_gateway.data.openpii1m import replace_socialnum_spans
from pii_gateway.generators.checksums.nir import is_valid_nir


def _make_row(source_text: str, privacy_mask: list[dict]) -> dict:
    """Build a minimal synthetic row with just the fields the function reads."""
    return {"source_text": source_text, "privacy_mask": privacy_mask}


def _assert_spans_match_text(row: dict) -> None:
    """Every span's recorded value must equal the substring at its own
    start/end in source_text -- the core invariant replace_socialnum_spans()
    must preserve for every span, not just the one it replaced.
    """
    for span in row["privacy_mask"]:
        actual = row["source_text"][span["start"] : span["end"]]
        assert actual == span["value"], (
            f"span {span!r} doesn't match text {actual!r}"
        )


def test_single_socialnum_replaced_with_valid_nir():
    row = _make_row(
        source_text="M. Dupont, NIR 254113106145230, né le 1 mars.",
        privacy_mask=[
            {"label": "TITLE", "start": 0, "end": 2, "value": "M.", "label_index": 1},
            {
                "label": "SOCIALNUM",
                "start": 15,
                "end": 30,
                "value": "254113106145230",
                "label_index": 1,
            },
        ],
    )
    # Validate the fixture itself before testing the function against it --
    # a wrong offset here would otherwise go unnoticed, since the
    # post-replacement check below only verifies internal consistency of
    # the *output*, not that the input was correct to begin with.
    _assert_spans_match_text(row)

    new_row = replace_socialnum_spans(row, random.Random(0))

    _assert_spans_match_text(new_row)

    socialnum_span = next(s for s in new_row["privacy_mask"] if s["label"] == "SOCIALNUM")
    assert is_valid_nir(socialnum_span["value"]) is True
    # The original fake value must actually be gone from the replaced span.
    assert socialnum_span["value"] != "254113106145230"


def test_span_after_socialnum_gets_offset_shifted():
    """A shorter or longer replacement value must shift every later span's
    offsets by exactly the length difference -- the specific failure mode
    this function exists to prevent.
    """
    # Original SOCIALNUM is unseparated (15 chars); generate_nir() may
    # produce a longer separated form (up to 21 chars with dots/dashes),
    # so the span after it is a real test of the shift, not a coincidence.
    row = _make_row(
        source_text="NIR:254113106145230;EMAIL:a@b.fr",
        privacy_mask=[
            {
                "label": "SOCIALNUM",
                "start": 4,
                "end": 19,
                "value": "254113106145230",
                "label_index": 1,
            },
            {"label": "EMAIL", "start": 26, "end": 32, "value": "a@b.fr", "label_index": 1},
        ],
    )
    _assert_spans_match_text(row)

    new_row = replace_socialnum_spans(row, random.Random(0))

    _assert_spans_match_text(new_row)
    email_span = next(s for s in new_row["privacy_mask"] if s["label"] == "EMAIL")
    assert email_span["value"] == "a@b.fr"


def test_multiple_socialnums_in_one_row_both_replaced_correctly():
    """Cascading offsets: a second SOCIALNUM's shift must account for the
    length change already introduced by the first one earlier in the row.
    """
    row = _make_row(
        source_text="A:254113106145230 B:254113106145230 end",
        privacy_mask=[
            {
                "label": "SOCIALNUM",
                "start": 2,
                "end": 17,
                "value": "254113106145230",
                "label_index": 1,
            },
            {
                "label": "SOCIALNUM",
                "start": 20,
                "end": 35,
                "value": "254113106145230",
                "label_index": 2,
            },
        ],
    )
    _assert_spans_match_text(row)

    new_row = replace_socialnum_spans(row, random.Random(0))

    _assert_spans_match_text(new_row)
    socialnum_spans = [s for s in new_row["privacy_mask"] if s["label"] == "SOCIALNUM"]
    assert len(socialnum_spans) == 2
    for span in socialnum_spans:
        assert is_valid_nir(span["value"]) is True


def test_row_without_socialnum_is_unchanged():
    row = _make_row(
        source_text="Just an EMAIL a@b.fr here.",
        privacy_mask=[{"label": "EMAIL", "start": 14, "end": 20, "value": "a@b.fr", "label_index": 1}],
    )
    _assert_spans_match_text(row)

    new_row = replace_socialnum_spans(row, random.Random(0))
    assert new_row == row


def test_reproducible_with_same_seed():
    row = _make_row(
        source_text="NIR 254113106145230 end",
        privacy_mask=[
            {
                "label": "SOCIALNUM",
                "start": 4,
                "end": 19,
                "value": "254113106145230",
                "label_index": 1,
            }
        ],
    )
    _assert_spans_match_text(row)

    result_a = replace_socialnum_spans(row, random.Random(99))
    result_b = replace_socialnum_spans(row, random.Random(99))
    assert result_a == result_b
