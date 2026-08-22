"""SIRET (French business establishment identifier): Luhn checksum
validation and synthetic generation.

A SIRET is 14 digits: SIREN (9-digit company identifier) + NIC (5-digit
establishment code). The full 14-digit number must satisfy the Luhn
checksum -- the same algorithm used for credit card numbers.

Scope: standard businesses only. La Poste establishments (SIREN 356000000)
are a documented historical exception -- they use "sum of all 14 digits is
a multiple of 5" instead of Luhn -- and are out of scope here, since this
project generates synthetic companies, not real La Poste addresses.
"""

import random


def _luhn_is_valid(digits: str) -> bool:
    """Check whether a string of digits satisfies the Luhn checksum.

    The Luhn algorithm: starting from the rightmost digit, double every
    second digit; if doubling pushes a digit above 9, subtract 9 (equivalent
    to summing its own two digits, e.g. 8*2=16 -> 1+6=7, which is 16-9).
    Sum every digit (doubled or not); the number is valid if that sum is a
    multiple of 10.
    """
    total = 0
    for index, char in enumerate(reversed(digits)):
        digit = int(char)
        if index % 2 == 1:  # every second digit, counting from the right
            digit *= 2
            if digit > 9:
                digit -= 9
        total += digit
    return total % 10 == 0


def _luhn_check_digit(partial_digits: str) -> str:
    """Compute the check digit that makes `partial_digits + check_digit` Luhn-valid.

    Args:
        partial_digits: every digit of the target number except the final
            check digit (e.g. the first 13 digits of a 14-digit SIRET).

    Returns:
        The single check digit, as a string.
    """
    total = 0
    # The check digit itself will occupy position 0 (from the right) in the
    # full number and is never doubled. So partial_digits' rightmost digit
    # sits at position 1 (doubled), the one before it at position 2
    # (undoubled), and so on -- one position further right than it would be
    # if partial_digits were being Luhn-summed on its own.
    for index, char in enumerate(reversed(partial_digits)):
        digit = int(char)
        position = index + 1
        if position % 2 == 1:
            digit *= 2
            if digit > 9:
                digit -= 9
        total += digit
    check_digit = (10 - (total % 10)) % 10
    return str(check_digit)


def is_valid_siret(siret: str) -> bool:
    """Check whether a 14-digit SIRET has a valid Luhn checksum.

    Args:
        siret: the SIRET as a string. Spaces are stripped before validation.

    Returns:
        True if all 14 digits satisfy the Luhn checksum.

    Raises:
        ValueError: if, after stripping spaces, the string isn't exactly
            14 digits.
    """
    cleaned = siret.replace(" ", "")
    if len(cleaned) != 14 or not cleaned.isdigit():
        raise ValueError(f"SIRET must be 14 digits (got {cleaned!r} from {siret!r})")
    return _luhn_is_valid(cleaned)


def generate_siret(rng: random.Random | None = None) -> str:
    """Generate a synthetic, Luhn-valid 14-digit SIRET.

    Args:
        rng: a `random.Random` instance to draw from. Pass a seeded instance
            for reproducible output. Defaults to the shared `random` module
            state if not given.

    Returns:
        A 14-digit string whose Luhn checksum is valid.
    """
    rng = rng or random
    first_13_digits = "".join(str(rng.randint(0, 9)) for _ in range(13))
    check_digit = _luhn_check_digit(first_13_digits)
    return first_13_digits + check_digit
