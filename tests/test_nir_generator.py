"""Tests for src/pii_gateway/generators/nir.py.

Covers: generated NIRs always pass is_valid_nir(), département codes stay
within the metropolitan-France scope, all four separator formats work, and
département sampling is weighted (not uniform) toward higher population.
"""

import random

import pytest

from pii_gateway.generators.checksums import is_valid_nir
from pii_gateway.generators.nir import _DEPARTEMENT_CODES, generate_nir


def test_generated_nirs_are_always_valid():
    """Generate a large sample with a fixed seed and confirm every single
    one passes is_valid_nir() -- this is the core correctness property: the
    generator's own checksum computation must always agree with the
    independent validator.
    """
    rng = random.Random(42)
    for _ in range(1000):
        assert is_valid_nir(generate_nir(rng=rng)) is True


def test_departement_code_is_always_metropolitan():
    """No generated NIR should ever use an overseas (97x/98x) or otherwise
    invalid département code -- this generator is explicitly scoped to
    metropolitan France (see nir.py module docstring / decisions.md D003).
    """
    rng = random.Random(7)
    for _ in range(500):
        nir = generate_nir(rng=rng)
        departement = nir[5:7]
        assert departement in _DEPARTEMENT_CODES
        assert not departement.startswith(("97", "98"))


def test_all_separator_formats_produce_valid_output():
    """Each of the four separator styles seen in real openpii-1m data
    (none, dash, space, dot) must still produce a NIR is_valid_nir() accepts.
    """
    rng = random.Random(1)
    for separator in ("", "-", " ", "."):
        nir = generate_nir(rng=rng, separator=separator)
        assert is_valid_nir(nir) is True


def test_invalid_separator_raises():
    with pytest.raises(ValueError):
        generate_nir(separator="/")


def test_departement_sampling_favors_higher_population():
    """Département 75 (Paris, ~2.1M) should be drawn far more often than
    48 (Lozère, ~76K) over many samples -- confirms sampling is actually
    weighted by population, not uniform across all 96 codes. Uses a fixed
    seed so this is a deterministic check, not a flaky statistical one.
    """
    rng = random.Random(123)
    departements = [generate_nir(rng=rng)[5:7] for _ in range(5000)]
    assert departements.count("75") > departements.count("48")
