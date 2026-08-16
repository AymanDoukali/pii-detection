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


def compute_nir_key(body: str) -> str:
    """Compute the 2-digit NIR clé (checksum) for a 13-character body.

    This is the shared arithmetic core used by both `is_valid_nir()` (to
    check an existing NIR's clé) and the NIR generator (to compute the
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
    # départements / malformed bodies -- let those propagate to the caller
    # rather than catching them here, same behavior as before this refactor.
    expected_key = compute_nir_key(body)
    return key == expected_key
