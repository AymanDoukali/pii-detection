"""Tests for src/pii_gateway/generators/eden_ai/round_planner.py."""

import pytest

from pii_gateway.generators.eden_ai.round_planner import build_round_plan


def test_round_counts_meet_or_exceed_targets():
    specs = build_round_plan(
        ["model-a"], pure_target=1500, mixed_target=1500, pii_free_target=1500, examples_per_round=20
    )
    pure = [s for s in specs if s.composition == "pure"]
    mixed = [s for s in specs if s.composition == "mixed"]
    pii_free = [s for s in specs if s.composition == "pii_free"]

    assert sum(s.example_count for s in pure) >= 1500
    assert sum(s.example_count for s in mixed) >= 1500
    assert sum(s.example_count for s in pii_free) >= 1500


def test_rounds_evenly_distributed_across_models():
    specs = build_round_plan(
        ["a", "b", "c"], pure_target=60, mixed_target=60, pii_free_target=0, examples_per_round=20
    )
    counts = {}
    for spec in specs:
        counts[spec.model] = counts.get(spec.model, 0) + 1

    # 3 pure rounds + 3 mixed rounds = 6 total, evenly divisible by 3 models.
    assert counts == {"a": 2, "b": 2, "c": 2}


def test_round_ids_are_unique():
    specs = build_round_plan(
        ["a"], pure_target=100, mixed_target=100, pii_free_target=100, examples_per_round=20
    )
    round_ids = {s.round_id for s in specs}
    assert len(round_ids) == len(specs)


def test_document_types_rotate():
    specs = build_round_plan(["a"], pure_target=100, mixed_target=0, pii_free_target=0, examples_per_round=20)
    document_types_seen = {s.document_type for s in specs}
    # 5 pure rounds needed for 100/20 -- should see more than one document type.
    assert len(document_types_seen) > 1


def test_pattern_types_rotate():
    specs = build_round_plan(["a"], pure_target=100, mixed_target=0, pii_free_target=0, examples_per_round=20)
    pattern_types_seen = {s.pattern_type_focus for s in specs}
    assert len(pattern_types_seen) > 1


def test_empty_models_raises():
    with pytest.raises(ValueError):
        build_round_plan([], pure_target=100, mixed_target=100, pii_free_target=100)


def test_zero_target_produces_no_rounds_for_that_composition():
    specs = build_round_plan(["a"], pure_target=0, mixed_target=100, pii_free_target=0, examples_per_round=20)
    assert all(s.composition == "mixed" for s in specs)


def test_pii_free_rounds_have_no_pattern_type_focus():
    specs = build_round_plan(["a"], pure_target=0, mixed_target=0, pii_free_target=100, examples_per_round=20)
    assert len(specs) > 0
    assert all(s.composition == "pii_free" for s in specs)
    assert all(s.pattern_type_focus is None for s in specs)


def test_default_targets_include_all_three_compositions():
    # Defaults (1,500 each) should produce a non-empty plan for every
    # composition without the caller having to specify pii_free_target --
    # this is the "reuse the same pipeline for PII-free" behavior.
    specs = build_round_plan(["a"])
    compositions_seen = {s.composition for s in specs}
    assert compositions_seen == {"pure", "mixed", "pii_free"}
