"""Tests for src/pii_gateway/generators/template_topup.py."""

import random

from pii_gateway.generators.checksums.iban import is_valid_iban
from pii_gateway.generators.checksums.siret import is_valid_siret
from pii_gateway.generators.template_topup import generate_topup_examples


def _assert_spans_match_text(record: dict) -> None:
    for span in record["privacy_mask"]:
        actual = record["source_text"][span["start"] : span["end"]]
        assert actual == span["value"], f"span {span!r} doesn't match text {actual!r}"


def test_generates_requested_counts():
    examples = generate_topup_examples(siret_count=5, iban_count=3, rng=random.Random(0))
    labels = [e["privacy_mask"][0]["label"] for e in examples]
    assert labels.count("SIRET") == 5
    assert labels.count("IBAN") == 3
    assert len(examples) == 8


def test_offsets_are_correct_for_every_example():
    examples = generate_topup_examples(siret_count=20, iban_count=20, rng=random.Random(1))
    for example in examples:
        _assert_spans_match_text(example)


def test_siret_values_are_checksum_valid():
    examples = generate_topup_examples(siret_count=20, iban_count=0, rng=random.Random(2))
    for example in examples:
        assert is_valid_siret(example["privacy_mask"][0]["value"]) is True


def test_iban_values_are_checksum_valid():
    examples = generate_topup_examples(siret_count=0, iban_count=20, rng=random.Random(3))
    for example in examples:
        assert is_valid_iban(example["privacy_mask"][0]["value"]) is True


def test_composition_is_mixed_and_document_type_excludes_medical():
    examples = generate_topup_examples(siret_count=20, iban_count=20, rng=random.Random(4))
    for example in examples:
        assert example["composition"] == "mixed"
        assert example["document_type"] != "compte_rendu_medical"


def test_siret_and_iban_are_interleaved_not_blocked():
    examples = generate_topup_examples(siret_count=10, iban_count=10, rng=random.Random(5))
    labels_in_order = [e["privacy_mask"][0]["label"] for e in examples]
    # If they weren't shuffled, this would be 10 SIRETs then 10 IBANs --
    # check the sequence isn't perfectly sorted that way.
    assert labels_in_order != ["SIRET"] * 10 + ["IBAN"] * 10


def test_zero_counts_produce_empty_list():
    assert generate_topup_examples(siret_count=0, iban_count=0, rng=random.Random(6)) == []


def test_sentence_diversity_far_exceeds_flat_template_count():
    """Regression test for the exact problem that motivated the
    combinatorial rewrite: with a flat list of ~10 templates, 700 examples
    would repeat the same skeleton ~70 times. With opener x core x closer
    composition, the number of distinct sentence *shapes* (the text with
    its value masked out, so two examples differing only in their SIRET
    digits count as the same shape) should be far higher than 10.
    """
    examples = generate_topup_examples(siret_count=700, iban_count=0, rng=random.Random(7))

    shapes = set()
    for example in examples:
        span = example["privacy_mask"][0]
        text = example["source_text"]
        # Mask out the value itself so only the surrounding sentence
        # structure is compared.
        shape = text[: span["start"]] + "{value}" + text[span["end"] :]
        shapes.add(shape)

    # 8 openers x 12 SIRET core clauses x 6 closers = 576 possible shapes --
    # comfortably more than an order of magnitude above the old flat-list
    # count of 10.
    assert len(shapes) > 100


def test_reproducible_with_same_seed():
    a = generate_topup_examples(siret_count=10, iban_count=10, rng=random.Random(99))
    b = generate_topup_examples(siret_count=10, iban_count=10, rng=random.Random(99))
    assert a == b
