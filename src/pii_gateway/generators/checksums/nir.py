"""NIR (numéro d'inscription au répertoire — the 15-digit French social
security number): checksum validation and synthetic generation.

Built per decision D003 (`decisions.md`): the week-1 audit of
ai4privacy/pii-masking-openpii-1m found its SOCIALNUM values don't implement
the real INSEE checksum (only 0.8% pass -- consistent with random chance,
~1/97), so a custom generator was needed to produce valid-checksum NIRs for
training. `is_valid_nir()` (used by the audit) and `generate_nir()` (used by
the training-data pipeline) share `compute_nir_key()` as their single source
of truth for the checksum arithmetic, so the two sides can never drift apart.

Scope: metropolitan France only (départements 01-19, 21-95, and Corsica
2A/2B). Overseas départements (971-988) use a different digit layout that
isn't implemented -- see UnhandledNirFormat below.
"""

import random

# NIR structure (15 digits total, INSEE rule):
#   1 digit  — sex (1 = male, 2 = female)
#   2 digits — year of birth (last two digits)
#   2 digits — month of birth (01-12, or special codes for unknown month)
#   2 digits — département of birth (01-95, 2A/2B for Corsica, 97-98 overseas)
#   3 digits — commune (INSEE code) or, for overseas, part of an extended
#              département/commune scheme
#   3 digits — order number (rank of registration within that department/
#              commune/period)
#   2 digits — clé (checksum key)
# The first 13 digits form the "body"; the checksum is:
#   clé = 97 - (body mod 97)
# Corsica is a special case: the two-letter département codes 2A and 2B are
# not valid inside the numeric mod-97 computation, so INSEE substitutes
# 2A -> 19 and 2B -> 18 in the body before computing the mod-97 remainder.

# Overseas départements (Guadeloupe 971, Martinique 972, Guyane 973,
# Réunion 974, and others up to 988) use a 3-digit département code instead
# of 2, which shifts the rest of the digit layout. This module does not
# implement that variant yet — see UnhandledNirFormat below. Handling it
# correctly requires a source-verified digit layout, which we don't have
# yet; better to say "unhandled" than to silently validate/invalidate wrong.
_OVERSEAS_DEPT_PREFIXES = ("97", "98")

# Corsica substitution table: the two-letter département code that appears
# in a NIR's département field maps to this numeric stand-in only for the
# purpose of the mod-97 calculation (it is NOT the real INSEE département
# number, which stays "2A"/"2B" in the human-readable NIR).
_CORSICA_SUBSTITUTIONS = {"2A": "19", "2B": "18"}


class UnhandledNirFormat(Exception):
    """Raised when a NIR uses a format this validator doesn't cover yet.

    Currently raised for overseas département codes (97x/98x), which use a
    different digit layout than the standard mod-97 rule this module
    implements. Callers (e.g. the audit notebook) should catch this and
    count these separately rather than treating them as invalid.
    """


def compute_nir_key(body: str) -> str:
    """Compute the 2-digit NIR clé (checksum) for a 13-character body.

    This is the shared arithmetic core used by both `is_valid_nir()` (to
    check an existing NIR's clé) and `generate_nir()` (to compute the
    correct clé for a freshly-assembled body) -- keeping it in one place
    means the validation and generation sides can never silently drift apart
    from each other.

    Args:
        body: the first 13 characters of a NIR (sex + year + month +
            département + commune + order), digits only, except the
            département field (characters 5-6) may be the Corsica letter
            codes "2A" or "2B".

    Returns:
        The 2-digit clé as a zero-padded string, e.g. "32" or "05".

    Raises:
        UnhandledNirFormat: if the département field (characters 5-6) starts
            with "97" or "98" (overseas territories) -- not implemented yet.
        ValueError: if body isn't exactly 13 characters, or contains
            non-digit characters outside the Corsica 2A/2B département case.
    """
    if len(body) != 13:
        raise ValueError(f"NIR body must be 13 characters (got {len(body)}): {body!r}")

    # Département code is characters at index 5-6 (0-indexed): 1 (sex) +
    # 2 (year) + 2 (month) = 5 digits before it.
    dept_code = body[5:7]

    if dept_code.startswith(_OVERSEAS_DEPT_PREFIXES):
        raise UnhandledNirFormat(
            f"Overseas département code {dept_code!r} not supported: {body!r}"
        )

    # Substitute the Corsica letter codes with their mod-97 stand-ins before
    # doing arithmetic -- "2A"/"2B" aren't valid int() input.
    numeric_body = body
    if dept_code in _CORSICA_SUBSTITUTIONS:
        numeric_body = numeric_body.replace(dept_code, _CORSICA_SUBSTITUTIONS[dept_code], 1)

    if not numeric_body.isdigit():
        raise ValueError(f"NIR body contains non-digit characters outside 2A/2B: {body!r}")

    key = 97 - (int(numeric_body) % 97)
    return f"{key:02d}"


def is_valid_nir(nir: str) -> bool:
    """Check whether a 15-digit (or 13+2-with-letters) NIR has a valid clé.

    Args:
        nir: the NIR as a string. Spaces, dashes, and dots are stripped
            before validation, so "185036912304532", "1 85 03 69 123 045 32",
            "1-85-03-69-123-045-32", and "1.85.03.69.123.045.32" are all
            accepted (real-world data uses all of these groupings). Corsica
            NIRs may contain "2A" or "2B" in the département position
            (characters 4-5 of the cleaned string).

    Returns:
        True if the checksum (clé, the last 2 digits) matches the mod-97
        computation over the first 13 digits (body); False otherwise.

    Raises:
        UnhandledNirFormat: if the NIR's département code (characters 4-5)
            starts with "97" or "98" (overseas territories) — this
            validator does not yet implement their digit layout.
        ValueError: if, after stripping spaces, dashes, and dots, the string
            isn't 15 characters long, or the digits (outside the Corsica
            2A/2B département letters) aren't numeric.
    """
    cleaned = nir.replace(" ", "").replace("-", "").replace(".", "")
    if len(cleaned) != 15:
        raise ValueError(f"NIR must be 15 digits (got {len(cleaned)}): {nir!r}")

    body = cleaned[:13]
    key = cleaned[13:]

    if not key.isdigit():
        raise ValueError(f"NIR clé must be numeric: {nir!r}")

    # compute_nir_key() raises UnhandledNirFormat/ValueError for overseas
    # départements / malformed bodies -- let those propagate to the caller.
    expected_key = compute_nir_key(body)
    return key == expected_key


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
