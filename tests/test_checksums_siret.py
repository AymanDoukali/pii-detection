"""Tests for src/pii_gateway/generators/checksums/siret.py.

Cross-checks the Luhn implementation against a well-known, independently
published test vector (not just self-consistency between our own generate/
validate functions), then tests the SIRET-specific generator/validator.
"""

import random

import pytest

from pii_gateway.generators.checksums.siret import (
    _luhn_is_valid,
    generate_siret,
    is_valid_siret,
)


def test_luhn_matches_well_known_valid_example():
    """"79927398713" is the canonical Luhn-valid example widely cited (e.g.
    on Wikipedia's Luhn algorithm page) -- independent of anything in this
    module, so this confirms the algorithm itself is implemented correctly
    before trusting any SIRET-specific test built on top of it.
    """
    assert _luhn_is_valid("79927398713") is True


def test_luhn_rejects_tampered_version_of_known_example():
    assert _luhn_is_valid("79927398710") is False


def test_generate_siret_is_always_valid():
    rng = random.Random(42)
    for _ in range(1000):
        assert is_valid_siret(generate_siret(rng)) is True


def test_generate_siret_length_is_14():
    siret = generate_siret(random.Random(1))
    assert len(siret) == 14
    assert siret.isdigit()


def test_is_valid_siret_accepts_spaces():
    siret = generate_siret(random.Random(2))
    spaced = f"{siret[:3]} {siret[3:6]} {siret[6:9]} {siret[9:]}"
    assert is_valid_siret(spaced) is True


def test_is_valid_siret_wrong_length_raises():
    with pytest.raises(ValueError):
        is_valid_siret("12345")


def test_is_valid_siret_non_digit_raises():
    with pytest.raises(ValueError):
        is_valid_siret("1234567890123X")


def test_reproducible_with_same_seed():
    a = generate_siret(random.Random(99))
    b = generate_siret(random.Random(99))
    assert a == b
