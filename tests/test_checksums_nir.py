"""Tests for src/pii_gateway/generators/checksums/nir.py — the NIR checksum rule.

Covers: a source-verified valid NIR, a deliberately-wrong-clé NIR (invalid),
a Corsica (2A/2B) NIR, and the overseas-département "unhandled" path.
"""

import pytest

from pii_gateway.generators.checksums.nir import UnhandledNirFormat, is_valid_nir


def test_valid_nir_matches_verified_vector():
    """body=1850369123045 -> clé=32 is a real, independently verified example
    (department 69 = Rhône, computed by hand against the mod-97 rule online).
    """
    assert is_valid_nir("185036912304532") is True


def test_valid_nir_accepts_spaced_format():
    """Same NIR as above, written the way it's usually displayed to humans
    (in space-separated groups) — the function must strip spaces first.
    """
    assert is_valid_nir("1 85 03 69 123 045 32") is True


def test_valid_nir_accepts_dash_separated_format():
    """Same NIR as the verified vector, dash-separated -- real openpii-1m
    data uses this format alongside space-separated and unseparated, so all
    three must be accepted.
    """
    assert is_valid_nir("1-85-03-69-123-045-32") is True


def test_valid_nir_accepts_dot_separated_format():
    """Same NIR as the verified vector, dot-separated -- also seen in
    openpii-1m data (e.g. "2.76.01.17146.462.36"), alongside dash- and
    space-separated.
    """
    assert is_valid_nir("1.85.03.69.123.045.32") is True


def test_invalid_nir_wrong_key_is_rejected():
    """Same body as the verified vector, but with the clé off by one (33
    instead of 32) -- must be rejected.
    """
    assert is_valid_nir("185036912304533") is False


def test_corsica_nir_is_self_consistent():
    """No independently-published Corsica test vector was available, so this
    test instead checks internal consistency: compute the expected clé using
    the same substitution rule (2B -> 18) the function itself documents, and
    confirm is_valid_nir agrees. This catches regressions in the Corsica
    substitution logic, even though it can't catch a wrong rule applied
    consistently on both sides -- worth replacing with a verified vector if
    one is found later.
    """
    body_with_letters = "290052B033010"  # sex=2, year=90, month=05, dept=2B, commune=033, order=010
    body_substituted = body_with_letters.replace("2B", "18")
    expected_key = 97 - (int(body_substituted) % 97)
    nir = f"{body_with_letters}{expected_key:02d}"

    assert is_valid_nir(nir) is True


def test_overseas_departement_raises_unhandled():
    """Guadeloupe (dept 971) NIRs use a 3-digit département code, which this
    validator doesn't parse yet -- it must raise rather than silently
    mis-validate, so callers (e.g. the audit notebook) can count these
    separately instead of polluting the valid/invalid counts.
    """
    with pytest.raises(UnhandledNirFormat):
        is_valid_nir("197059712345601")  # dept field starts with "97"


def test_wrong_length_raises_value_error():
    """Sanity check: malformed input length should fail loudly, not attempt
    a checksum computation on garbage.
    """
    with pytest.raises(ValueError):
        is_valid_nir("12345")
