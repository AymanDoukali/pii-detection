"""Tests for src/pii_gateway/generators/eden_ai/schema.py.

Covers the happy path, every semantic validation rule, the casing/format
normalization added after a real generation run, and -- the main behavior
change -- that a response with some bad lines still keeps the good ones
rather than discarding the whole thing.
"""

import json

import pytest

from pii_gateway.generators.eden_ai.schema import (
    GenerationValidationError,
    parse_generation_response,
)


def _line(**fields) -> str:
    return json.dumps(fields)


def test_valid_pure_tier3_example():
    raw = _line(
        text="la sœur du patient est arrivée",
        entities=[{"label": "TIER3", "value": "la sœur du patient", "pattern_type": "kinship"}],
        document_type="courrier_administratif",
        composition="pure",
    )
    examples, skipped = parse_generation_response(raw)
    assert len(examples) == 1
    assert examples[0].entities[0].label == "TIER3"
    assert skipped == []


def test_valid_mixed_example_with_tier1_and_tier3():
    raw = _line(
        text="M. Lefevre, gendre du directeur, a signe le 3 avril 2026.",
        entities=[
            {"label": "SURNAME", "value": "Lefevre", "pattern_type": None},
            {"label": "TIER3", "value": "gendre du directeur", "pattern_type": "kinship"},
            {"label": "DATE", "value": "3 avril 2026", "pattern_type": None},
        ],
        document_type="courrier_administratif",
        composition="mixed",
    )
    examples, _ = parse_generation_response(raw)
    assert len(examples[0].entities) == 3


def test_valid_pii_free_example():
    raw = _line(
        text="Les factures doivent etre transmises avant la fin du mois.",
        entities=[],
        document_type="note_rh",
        composition="pii_free",
    )
    examples, _ = parse_generation_response(raw)
    assert examples[0].entities == []


def test_multiple_valid_lines_all_parsed():
    raw = "\n".join(
        [
            _line(text="a@b.fr", entities=[{"label": "EMAIL", "value": "a@b.fr"}],
                  document_type="email", composition="mixed"),
            _line(text="clean text here", entities=[], document_type="email", composition="pii_free"),
        ]
    )
    examples, skipped = parse_generation_response(raw)
    assert len(examples) == 2
    assert skipped == []


def test_one_bad_line_among_good_ones_is_skipped_not_fatal():
    """The main behavior this module exists to provide: a response with
    some malformed lines still returns whatever good examples the other
    lines produced, instead of discarding everything.
    """
    good_1 = _line(text="a@b.fr", entities=[{"label": "EMAIL", "value": "a@b.fr"}],
                    document_type="email", composition="mixed")
    bad = "{not valid json"
    good_2 = _line(text="clean text here", entities=[], document_type="email", composition="pii_free")

    examples, skipped = parse_generation_response("\n".join([good_1, bad, good_2]))

    assert len(examples) == 2
    assert len(skipped) == 1
    assert "line 2" in skipped[0]


def test_several_different_bad_lines_all_skipped_independently():
    good = _line(text="a@b.fr", entities=[{"label": "EMAIL", "value": "a@b.fr"}],
                 document_type="email", composition="mixed")
    bad_json = "{not valid json"
    bad_composition = _line(text="x", entities=[], document_type="email", composition="nonsense")
    bad_label = _line(text="x", entities=[{"label": "NOT_A_LABEL", "value": "x"}],
                       document_type="email", composition="mixed")

    examples, skipped = parse_generation_response(
        "\n".join([good, bad_json, bad_composition, bad_label])
    )

    assert len(examples) == 1
    assert len(skipped) == 3


def test_all_lines_bad_raises():
    raw = "\n".join(["{not valid json", "{also not valid"])
    with pytest.raises(GenerationValidationError, match="no valid JSONL"):
        parse_generation_response(raw)


def test_single_bad_line_raises_since_nothing_else_to_keep():
    with pytest.raises(GenerationValidationError, match="no valid JSONL"):
        parse_generation_response("{not valid json")


def test_missing_required_field_is_skipped_not_fatal_alongside_good_line():
    good = _line(text="clean", entities=[], document_type="email", composition="pii_free")
    incomplete = json.dumps({"text": "hello", "entities": []})  # missing document_type, composition
    examples, skipped = parse_generation_response("\n".join([good, incomplete]))
    assert len(examples) == 1
    assert len(skipped) == 1


def test_composition_pii_free_prose_variant_is_normalized():
    """A real generation run showed models echoing the human-readable prose
    ("PII-free") from the prompt into the composition field verbatim,
    instead of the literal enum value ("pii_free"). This must be accepted
    and normalized, not rejected.
    """
    raw = _line(text="clean text", entities=[], document_type="email", composition="PII-free")
    examples, skipped = parse_generation_response(raw)
    assert skipped == []
    assert examples[0].composition == "pii_free"


def test_composition_case_and_space_variants_normalized():
    for variant in ("Pure", "MIXED", "Pii Free", "pii-free"):
        entities = [{"label": "TIER3", "value": "x", "pattern_type": "kinship"}] if "pure" in variant.lower() or "mix" in variant.lower() else []
        raw = _line(text="x", entities=entities, document_type="email", composition=variant)
        examples, skipped = parse_generation_response(raw)
        assert skipped == [], f"variant {variant!r} should have been accepted"


def test_unknown_composition_after_normalization_is_skipped():
    raw = _line(text="hello", entities=[], document_type="email", composition="something_else")
    with pytest.raises(GenerationValidationError, match="no valid JSONL"):
        parse_generation_response(raw)


def test_pii_free_with_entities_is_skipped():
    raw = _line(
        text="Contact a@b.fr",
        entities=[{"label": "EMAIL", "value": "a@b.fr"}],
        document_type="email",
        composition="pii_free",
    )
    with pytest.raises(GenerationValidationError, match="pii_free"):
        parse_generation_response(raw)


def test_label_case_variant_is_normalized():
    raw = _line(text="a@b.fr", entities=[{"label": "email", "value": "a@b.fr"}],
                document_type="email", composition="mixed")
    examples, skipped = parse_generation_response(raw)
    assert skipped == []
    assert examples[0].entities[0].label == "EMAIL"


def test_unknown_label_is_skipped():
    raw = _line(
        text="hello world",
        entities=[{"label": "NOT_A_REAL_LABEL", "value": "hello"}],
        document_type="email",
        composition="mixed",
    )
    with pytest.raises(GenerationValidationError, match="no valid JSONL"):
        parse_generation_response(raw)


def test_tier3_without_pattern_type_is_skipped():
    raw = _line(
        text="la soeur du patient",
        entities=[{"label": "TIER3", "value": "la soeur du patient"}],  # no pattern_type
        document_type="email",
        composition="pure",
    )
    with pytest.raises(GenerationValidationError, match="no valid JSONL"):
        parse_generation_response(raw)


def test_tier3_with_bad_pattern_type_is_skipped():
    raw = _line(
        text="la soeur du patient",
        entities=[{"label": "TIER3", "value": "la soeur du patient", "pattern_type": "made_up_type"}],
        document_type="email",
        composition="pure",
    )
    with pytest.raises(GenerationValidationError, match="no valid JSONL"):
        parse_generation_response(raw)


def test_non_tier3_with_pattern_type_is_skipped():
    raw = _line(
        text="a@b.fr",
        entities=[{"label": "EMAIL", "value": "a@b.fr", "pattern_type": "kinship"}],
        document_type="email",
        composition="mixed",
    )
    with pytest.raises(GenerationValidationError, match="no valid JSONL"):
        parse_generation_response(raw)


def test_value_not_in_text_is_skipped():
    raw = _line(
        text="la soeur du patient est arrivee",
        entities=[{"label": "TIER3", "value": "le frere du patient", "pattern_type": "kinship"}],
        document_type="email",
        composition="pure",
    )
    with pytest.raises(GenerationValidationError, match="no valid JSONL"):
        parse_generation_response(raw)


def test_empty_response_raises():
    with pytest.raises(GenerationValidationError, match="no valid JSONL"):
        parse_generation_response("")


def test_blank_lines_are_ignored_not_counted_as_skipped():
    raw = "\n\n" + _line(text="clean", entities=[], document_type="email", composition="pii_free") + "\n\n"
    examples, skipped = parse_generation_response(raw)
    assert len(examples) == 1
    assert skipped == []
