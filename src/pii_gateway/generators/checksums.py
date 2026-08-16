"""Checksum validators for French PII identifier formats (Tier 2).

Currently implements the NIR (numéro d'inscription au répertoire — the
15-digit French social security number) checksum rule. Used both by the
week-1 openpii-1m audit (to check whether the dataset's SOCIALNUM values are
real, valid-checksum NIRs) and later by Tier 2 checksum-based validation.
"""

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

    # Département code is characters at index 3-4 (0-indexed), i.e. the
    # 4th and 5th digits: 1 (sex) + 2 (year) + 2 (month) = 5 digits before it.
    dept_code = cleaned[5:7]

    if dept_code.startswith(_OVERSEAS_DEPT_PREFIXES):
        raise UnhandledNirFormat(
            f"Overseas département code {dept_code!r} not supported: {nir!r}"
        )

    body = cleaned[:13]
    key = cleaned[13:]

    # Substitute the Corsica letter codes with their mod-97 stand-ins before
    # doing arithmetic — "2A"/"2B" aren't valid int() input.
    if dept_code in _CORSICA_SUBSTITUTIONS:
        body = body.replace(dept_code, _CORSICA_SUBSTITUTIONS[dept_code], 1)

    if not body.isdigit() or not key.isdigit():
        raise ValueError(f"NIR contains non-digit characters outside 2A/2B: {nir!r}")

    expected_key = 97 - (int(body) % 97)
    return int(key) == expected_key
