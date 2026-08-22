"""French IBAN: RIB key computation and IBAN check-digit validation/generation.

A French IBAN is "FR" + 2 check digits + a 23-character BBAN (5-digit bank
code + 5-digit branch code + 11-character account number + 2-digit RIB key)
= 27 characters total. Two distinct checksum layers are involved:

1. The RIB key (a French-specific rule, not part of the IBAN standard):
   clé = 97 - ((89*bank_code + 15*branch_code + 3*account_number) mod 97),
   with account-number letters mapped through a dedicated 1-9 substitution
   table (NOT the standard A=10..Z=35 IBAN letter mapping used in step 2 --
   these are two different letter-to-digit rules used in two different
   places, easy to conflate).
2. The IBAN check digits themselves, computed via the international ISO
   7064 MOD 97-10 algorithm: move the country code to the end (as digits,
   A=10..Z=35), append "00" as a placeholder for the check digits, take the
   whole number mod 97, and the real check digits are 98 minus that
   remainder.

Scope: account numbers are generated as 11 digits (no letters). Real French
account numbers can technically contain letters, but modern ones are
typically numeric -- keeping generation digit-only avoids needing to encode
the RIB-key letter table for values we're producing ourselves, while
`compute_rib_key()` still accepts letters in case it's ever called on real
account numbers.
"""

import random

# The RIB key's own letter-to-digit substitution table -- distinct from the
# standard IBAN letter mapping (A=10, B=11, ..., Z=35) used in
# compute_iban_check_digits(). Mixing these two up is the most likely
# mistake when implementing this by hand.
_RIB_LETTER_TO_DIGIT = {
    "A": 1, "J": 1,
    "B": 2, "K": 2, "S": 2,
    "C": 3, "L": 3, "T": 3,
    "D": 4, "M": 4, "U": 4,
    "E": 5, "N": 5, "V": 5,
    "F": 6, "O": 6, "W": 6,
    "G": 7, "P": 7, "X": 7,
    "H": 8, "Q": 8, "Y": 8,
    "I": 9, "R": 9, "Z": 9,
}

# Standard IBAN letter-to-digit mapping (ISO 7064 / ISO 13616): A=10, B=11,
# ..., Z=35. Used only for the two country-code letters ("FR") in the
# IBAN-check-digit computation -- unrelated to the RIB table above. Since
# the country code is always "FR" for what this module generates, this is
# hardcoded as "1527" (F=15, R=27) rather than implemented generically.
_FR_AS_IBAN_DIGITS = "1527"

_BBAN_LENGTH = 23  # 5 (bank) + 5 (branch) + 11 (account) + 2 (RIB key)


def _rib_numeric_value(text: str) -> int:
    """Convert bank code / branch code / account number into the integer
    used in the RIB key formula, mapping any letters through the RIB-specific
    substitution table (digits pass through unchanged).
    """
    digits = "".join(
        str(_RIB_LETTER_TO_DIGIT[char]) if char.isalpha() else char for char in text.upper()
    )
    return int(digits)


def compute_rib_key(bank_code: str, branch_code: str, account_number: str) -> str:
    """Compute the 2-digit RIB key for a bank code / branch code / account number.

    Args:
        bank_code: 5-character bank code (digits).
        branch_code: 5-character branch code (digits).
        account_number: 11-character account number (digits, or letters
            mapped through the RIB substitution table).

    Returns:
        The 2-digit RIB key as a zero-padded string.
    """
    total = (
        89 * _rib_numeric_value(bank_code)
        + 15 * _rib_numeric_value(branch_code)
        + 3 * _rib_numeric_value(account_number)
    )
    key = 97 - (total % 97)
    return f"{key:02d}"


def compute_iban_check_digits(bban: str) -> str:
    """Compute the 2-digit IBAN check digits for a French BBAN, per ISO 7064 MOD 97-10.

    Args:
        bban: the 23-character BBAN (bank code + branch code + account
            number + RIB key), digits only.

    Returns:
        The 2-digit check digits as a zero-padded string.

    Raises:
        ValueError: if `bban` isn't exactly 23 digits.
    """
    if len(bban) != _BBAN_LENGTH or not bban.isdigit():
        raise ValueError(f"BBAN must be {_BBAN_LENGTH} digits (got {bban!r})")

    # ISO 7064 MOD 97-10: rearrange as BBAN + country-code-as-digits +
    # placeholder check digits "00", then the real check digits are
    # 98 minus that number mod 97.
    numeric_string = bban + _FR_AS_IBAN_DIGITS + "00"
    remainder = int(numeric_string) % 97
    check_digits = 98 - remainder
    return f"{check_digits:02d}"


def is_valid_iban(iban: str) -> bool:
    """Check whether a French IBAN's check digits and RIB key are both correct.

    Args:
        iban: the IBAN as a string. Spaces are stripped before validation.

    Returns:
        True if the check digits match the ISO 7064 computation over the
        BBAN, AND the BBAN's own RIB key matches the bank/branch/account
        portion -- i.e. both checksum layers are internally consistent.

    Raises:
        ValueError: if the cleaned string isn't a 27-character "FR..." IBAN
            with a 23-digit BBAN.
    """
    cleaned = iban.replace(" ", "").upper()
    if len(cleaned) != 27 or not cleaned.startswith("FR"):
        raise ValueError(f"expected a 27-character French IBAN (got {cleaned!r} from {iban!r})")

    check_digits = cleaned[2:4]
    bban = cleaned[4:]
    if len(bban) != _BBAN_LENGTH or not bban.isdigit():
        raise ValueError(f"BBAN portion must be {_BBAN_LENGTH} digits (got {bban!r})")

    if check_digits != compute_iban_check_digits(bban):
        return False

    bank_code, branch_code, account_number, rib_key = bban[:5], bban[5:10], bban[10:21], bban[21:23]
    return rib_key == compute_rib_key(bank_code, branch_code, account_number)


def generate_iban(rng: random.Random | None = None) -> str:
    """Generate a synthetic, valid French IBAN (correct RIB key AND check digits).

    Args:
        rng: a `random.Random` instance to draw from. Pass a seeded instance
            for reproducible output. Defaults to the shared `random` module
            state if not given.

    Returns:
        A 27-character string starting with "FR", internally consistent
        under both `is_valid_iban()` checks.
    """
    rng = rng or random

    bank_code = f"{rng.randint(0, 99999):05d}"
    branch_code = f"{rng.randint(0, 99999):05d}"
    account_number = "".join(str(rng.randint(0, 9)) for _ in range(11))

    rib_key = compute_rib_key(bank_code, branch_code, account_number)
    bban = bank_code + branch_code + account_number + rib_key
    check_digits = compute_iban_check_digits(bban)

    return f"FR{check_digits}{bban}"
