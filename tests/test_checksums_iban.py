"""Tests for src/pii_gateway/generators/checksums/iban.py.

`_standard_iban_mod97_remainder` below is a from-scratch reimplementation
of the universal ISO 7064 MOD 97-10 IBAN validity rule (rearrange, map
letters A=10..Z=35, mod 97 must equal 1 for any valid IBAN, of any
country) -- independent of iban.py's own logic, so generate_iban()'s output
is cross-checked against the international standard, not just against
this module agreeing with itself.
"""

import random

import pytest

from pii_gateway.generators.checksums.iban import (
    compute_iban_check_digits,
    compute_rib_key,
    generate_iban,
    is_valid_iban,
)


def _standard_iban_mod97_remainder(iban: str) -> int:
    """Independent reimplementation of the universal IBAN check: move the
    first 4 characters (country code + check digits) to the end, convert
    every letter to two digits (A=10, ..., Z=35 -- int(ch, 36) gives exactly
    this for a single base-36 digit), and take the whole number mod 97.
    A valid IBAN's remainder is always 1, for any ISO 13616 country.
    """
    rearranged = iban[4:] + iban[:4]
    numeric_string = "".join(str(int(char, 36)) for char in rearranged.upper())
    return int(numeric_string) % 97


def test_generated_iban_passes_the_universal_mod97_check():
    rng = random.Random(42)
    for _ in range(500):
        iban = generate_iban(rng)
        assert _standard_iban_mod97_remainder(iban) == 1


def test_generated_iban_passes_is_valid_iban():
    rng = random.Random(7)
    for _ in range(500):
        assert is_valid_iban(generate_iban(rng)) is True


def test_generated_iban_format():
    iban = generate_iban(random.Random(1))
    assert len(iban) == 27
    assert iban.startswith("FR")
    assert iban[2:].isdigit()


def test_tampered_check_digits_fail_validation():
    iban = generate_iban(random.Random(3))
    # Flip the check digits to something that can't be right (mod-97 check
    # digits are never "00").
    tampered = iban[:2] + "00" + iban[4:]
    assert is_valid_iban(tampered) is False


def test_tampered_rib_key_fails_validation():
    iban = generate_iban(random.Random(4))
    original_rib_key = iban[-2:]
    bad_rib_key = "00" if original_rib_key != "00" else "01"
    tampered = iban[:-2] + bad_rib_key
    assert is_valid_iban(tampered) is False


def test_is_valid_iban_wrong_length_raises():
    with pytest.raises(ValueError):
        is_valid_iban("FR1234")


def test_is_valid_iban_wrong_country_raises():
    with pytest.raises(ValueError):
        is_valid_iban("DE" + "12" + "0" * 23)


def test_compute_rib_key_is_deterministic():
    key_a = compute_rib_key("12345", "67890", "12345678901")
    key_b = compute_rib_key("12345", "67890", "12345678901")
    assert key_a == key_b
    assert len(key_a) == 2


def test_compute_iban_check_digits_wrong_bban_length_raises():
    with pytest.raises(ValueError):
        compute_iban_check_digits("123")


def test_reproducible_with_same_seed():
    a = generate_iban(random.Random(99))
    b = generate_iban(random.Random(99))
    assert a == b
