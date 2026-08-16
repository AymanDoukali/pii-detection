"""Synthetic NIR (French social security number) generator, for Tier 2
training data.

Built per decision D003 (`decisions.md`): the week-1 audit of
ai4privacy/pii-masking-openpii-1m found its SOCIALNUM values don't implement
the real INSEE checksum (only 0.8% pass -- consistent with random chance,
~1/97), so a custom generator is needed to produce valid-checksum NIRs for
training.

Scope: metropolitan France only (départements 01-19, 21-95, and Corsica
2A/2B) -- matches what `checksums.py::is_valid_nir` currently validates.
Overseas départements (971-988) are out of scope for both modules.
"""

import random

from pii_gateway.generators.checksums import compute_nir_key

# Real 2023 population figures (INSEE reference populations, via Wikipedia's
# "Liste des départements français classés par population et superficie").
# Used to weight département sampling so generated NIRs reflect a realistic
# geographic distribution (e.g. Paris/Nord appear far more often than
# Lozère), rather than each département being equally likely.
#
# Known approximation: département 69 (Rhône) is listed at its post-2015
# population, after "Métropole de Lyon" was split out as a separate
# collectivity that keeps the same "69" département code on addresses/NIRs
# -- so this weight under-represents how often "69" actually appears in
# real French documents. Not corrected here since it's a single-département
# edge case and the goal is realistic diversity, not exact demographic
# accuracy.
_DEPARTEMENT_POPULATIONS: dict[str, int] = {
    "01": 679344, "02": 523342, "03": 333298, "04": 168054, "05": 143467,
    "06": 1128418, "07": 334231, "08": 265893, "09": 155722, "10": 310447,
    "11": 379648, "12": 279609, "13": 2087658, "14": 709441, "15": 144196,
    "16": 352683, "17": 672279, "18": 298660, "19": 240826, "21": 540100,
    "22": 611859, "23": 115527, "24": 417614, "25": 547163, "26": 524207,
    "27": 602714, "28": 433129, "29": 933455, "30": 770940, "31": 1471468,
    "32": 192645, "33": 1690493, "34": 1230289, "35": 1120666, "36": 216069,
    "37": 619362, "38": 1298990, "39": 257973, "40": 433570, "41": 328543,
    "42": 774133, "43": 228654, "44": 1487570, "45": 691268, "46": 176473,
    "47": 333602, "48": 76486, "49": 833776, "50": 497522, "51": 563076,
    "52": 168331, "53": 305468, "54": 732236, "55": 180290, "56": 783390,
    "57": 1051309, "58": 201417, "59": 2615635, "60": 829899, "61": 275201,
    "62": 1457905, "63": 664453, "64": 706564, "65": 231349, "66": 496855,
    "67": 1163810, "68": 770738, "69": 478313, "70": 233185, "71": 550310,
    "72": 566733, "73": 448226, "74": 861158, "75": 2103778, "76": 1260964,
    "77": 1468108, "78": 1485086, "79": 375229, "80": 565413, "81": 397352,
    "82": 265817, "83": 1119307, "84": 572056, "85": 713609, "86": 438897,
    "87": 373167, "88": 357248, "89": 332267, "90": 140255, "91": 1338485,
    "92": 1654712, "93": 1704316, "94": 1426929, "95": 1281653,
    "2A": 168306, "2B": 187180,
}

# random.choices() wants two parallel sequences: the population to sample
# from, and a matching weights sequence. Precomputing these once at import
# time (rather than rebuilding dict.keys()/values() on every call) avoids
# redundant work if this generator is called many times, e.g. when building
# a training set.
_DEPARTEMENT_CODES = list(_DEPARTEMENT_POPULATIONS.keys())
_DEPARTEMENT_WEIGHTS = list(_DEPARTEMENT_POPULATIONS.values())

# Plausible age range for a person a French administrative/business document
# would plausibly mention, in years. Sampling birth year uniformly within
# this window (rather than uniformly across all 100 possible YY values 00-99,
# which would include implausible ages like 5 or 105) keeps generated NIRs
# closer to what real documents contain.
_MIN_PLAUSIBLE_AGE = 18
_MAX_PLAUSIBLE_AGE = 90

_VALID_SEPARATORS = ("", "-", " ", ".")


def generate_nir(
    rng: random.Random | None = None,
    reference_year: int = 2026,
    separator: str = "",
) -> str:
    """Generate a synthetic, valid-checksum NIR for metropolitan France.

    Args:
        rng: a `random.Random` instance to draw from. Pass a seeded instance
            (`random.Random(42)`) for reproducible output, e.g. in tests or
            when a training run needs to be exactly repeatable. Defaults to
            the shared `random` module state if not given.
        reference_year: the year "today" is considered to be, used only to
            convert a sampled age into a birth-year suffix. Doesn't need to
            track the real calendar year precisely -- it just anchors what
            range of YY values counts as a plausible birth year.
        separator: one of "", "-", " ", "." -- controls how the returned
            NIR's fields are joined. These are the four formats actually
            observed in the openpii-1m SOCIALNUM data during the week-1
            audit, so generated training data can mimic that surface
            variety instead of only ever producing one canonical shape.

    Returns:
        A 15-digit NIR string (with `separator` inserted between fields)
        whose clé is a correct mod-97 checksum over the rest of the number.

    Raises:
        ValueError: if `separator` isn't one of the four supported values.
    """
    if separator not in _VALID_SEPARATORS:
        raise ValueError(f"separator must be one of {_VALID_SEPARATORS}, got {separator!r}")

    rng = rng or random

    sex = rng.choice(["1", "2"])

    age = rng.randint(_MIN_PLAUSIBLE_AGE, _MAX_PLAUSIBLE_AGE)
    birth_year = reference_year - age
    year = f"{birth_year % 100:02d}"

    month = f"{rng.randint(1, 12):02d}"

    # random.choices() (plural -- distinct from random.choice()) draws from
    # a population with per-item weights, here the real population figures
    # above, so higher-population départements are proportionally more
    # likely to be picked. k=1 draws one item; [0] unwraps the
    # single-element list it returns.
    departement = rng.choices(_DEPARTEMENT_CODES, weights=_DEPARTEMENT_WEIGHTS, k=1)[0]

    # Commune and order number stay uniform random within their digit
    # ranges (see decisions.md D003 discussion / the "département-weighted
    # only" scope choice) -- full commune-level population weighting would
    # need INSEE's ~36,000-row commune reference table, more data dependency
    # than this project's realism bar calls for.
    commune = f"{rng.randint(1, 990):03d}"
    order = f"{rng.randint(1, 999):03d}"

    body = f"{sex}{year}{month}{departement}{commune}{order}"
    key = compute_nir_key(body)

    fields = [sex, year, month, departement, commune, order, key]
    return separator.join(fields)
