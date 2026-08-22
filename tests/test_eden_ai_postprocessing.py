"""Tests for src/pii_gateway/generators/eden_ai/postprocessing.py.

Covers offset resolution (including the duplicate-value collision case),
SIRET/IBAN checksum substitution with correct offset shifting, and the
final output shape.
"""

import random

import pytest

from pii_gateway.generators.checksums.iban import is_valid_iban
from pii_gateway.generators.checksums.siret import is_valid_siret
from pii_gateway.generators.eden_ai.postprocessing import (
    PostprocessingError,
    postprocess_example,
)
from pii_gateway.generators.eden_ai.schema import GeneratedEntity, GeneratedExample


def _assert_spans_match_text(record: dict) -> None:
    for span in record["privacy_mask"]:
        actual = record["source_text"][span["start"] : span["end"]]
        assert actual == span["value"], f"span {span!r} doesn't match text {actual!r}"


def test_single_entity_offset_resolved_correctly():
    example = GeneratedExample(
        text="la sœur du patient est arrivée",
        entities=[GeneratedEntity(label="TIER3", value="la sœur du patient", pattern_type="kinship")],
        document_type="courrier_administratif",
        composition="pure",
    )
    record = postprocess_example(example, random.Random(0))

    _assert_spans_match_text(record)
    span = record["privacy_mask"][0]
    assert span["start"] == 0
    assert span["end"] == len("la sœur du patient")
    assert span["pattern_type"] == "kinship"


def test_non_tier3_span_has_no_pattern_type_key():
    example = GeneratedExample(
        text="Contact a@b.fr",
        entities=[GeneratedEntity(label="EMAIL", value="a@b.fr")],
        document_type="email_professionnel",
        composition="mixed",
    )
    record = postprocess_example(example, random.Random(0))
    assert "pattern_type" not in record["privacy_mask"][0]


def test_multiple_entities_sorted_left_to_right():
    example = GeneratedExample(
        text="M. Lefevre, gendre du directeur, a signe le 3 avril 2026.",
        entities=[
            GeneratedEntity(label="TIER3", value="gendre du directeur", pattern_type="kinship"),
            GeneratedEntity(label="SURNAME", value="Lefevre"),
            GeneratedEntity(label="DATE", value="3 avril 2026"),
        ],
        document_type="courrier_administratif",
        composition="mixed",
    )
    record = postprocess_example(example, random.Random(0))

    _assert_spans_match_text(record)
    labels_in_order = [span["label"] for span in record["privacy_mask"]]
    assert labels_in_order == ["SURNAME", "TIER3", "DATE"]


def test_duplicate_value_resolves_to_distinct_non_overlapping_spans():
    example = GeneratedExample(
        text="Jean a parle a Jean hier",
        entities=[
            GeneratedEntity(label="GIVENNAME", value="Jean"),
            GeneratedEntity(label="GIVENNAME", value="Jean"),
        ],
        document_type="email_professionnel",
        composition="mixed",
    )
    record = postprocess_example(example, random.Random(0))

    _assert_spans_match_text(record)
    starts = sorted(span["start"] for span in record["privacy_mask"])
    assert starts == [0, 15]  # first and second "Jean" occurrences


def test_unresolvable_value_raises_postprocessing_error():
    # Constructed directly (bypassing schema.py's own "value in text" check,
    # which only runs inside parse_generation_response) to test
    # postprocessing's own defense independently.
    example = GeneratedExample(
        text="hello world",
        entities=[GeneratedEntity(label="EMAIL", value="not-present@example.com")],
        document_type="email_professionnel",
        composition="mixed",
    )
    with pytest.raises(PostprocessingError):
        postprocess_example(example, random.Random(0))


def test_third_duplicate_with_only_two_occurrences_raises():
    example = GeneratedExample(
        text="Jean et Jean",
        entities=[
            GeneratedEntity(label="GIVENNAME", value="Jean"),
            GeneratedEntity(label="GIVENNAME", value="Jean"),
            GeneratedEntity(label="GIVENNAME", value="Jean"),
        ],
        document_type="email_professionnel",
        composition="mixed",
    )
    with pytest.raises(PostprocessingError):
        postprocess_example(example, random.Random(0))


def test_siret_placeholder_replaced_with_valid_checksum():
    example = GeneratedExample(
        text="SIRET: 11111111111111 pour cette societe.",
        entities=[GeneratedEntity(label="SIRET", value="11111111111111")],
        document_type="courrier_administratif",
        composition="mixed",
    )
    record = postprocess_example(example, random.Random(0))

    _assert_spans_match_text(record)
    span = record["privacy_mask"][0]
    assert span["value"] != "11111111111111"
    assert is_valid_siret(span["value"]) is True


def test_iban_placeholder_replaced_with_valid_checksum():
    example = GeneratedExample(
        text="IBAN: FR1111111111111111111111111 svp.",
        entities=[GeneratedEntity(label="IBAN", value="FR1111111111111111111111111")],
        document_type="courrier_administratif",
        composition="mixed",
    )
    record = postprocess_example(example, random.Random(0))

    _assert_spans_match_text(record)
    span = record["privacy_mask"][0]
    assert is_valid_iban(span["value"]) is True


def test_checksum_substitution_shifts_later_span_offsets():
    """The real generated SIRET/IBAN is very unlikely to be the exact same
    length as the placeholder -- confirms every later span's offsets are
    correctly shifted, not just the replaced one's.
    """
    example = GeneratedExample(
        text="SIRET:99999999999999;EMAIL:a@b.fr",
        entities=[
            GeneratedEntity(label="SIRET", value="99999999999999"),
            GeneratedEntity(label="EMAIL", value="a@b.fr"),
        ],
        document_type="courrier_administratif",
        composition="mixed",
    )
    record = postprocess_example(example, random.Random(0))

    _assert_spans_match_text(record)
    email_span = next(s for s in record["privacy_mask"] if s["label"] == "EMAIL")
    assert email_span["value"] == "a@b.fr"


def test_output_has_privacy_mask_shape():
    example = GeneratedExample(
        text="clean text",
        entities=[],
        document_type="note_rh",
        composition="pii_free",
    )
    record = postprocess_example(example, random.Random(0))
    assert set(record.keys()) == {"source_text", "privacy_mask", "document_type", "composition"}
    assert record["privacy_mask"] == []


def test_reproducible_with_same_seed():
    example = GeneratedExample(
        text="SIRET: 11111111111111 here.",
        entities=[GeneratedEntity(label="SIRET", value="11111111111111")],
        document_type="email_professionnel",
        composition="mixed",
    )
    result_a = postprocess_example(example, random.Random(99))
    result_b = postprocess_example(example, random.Random(99))
    assert result_a == result_b
