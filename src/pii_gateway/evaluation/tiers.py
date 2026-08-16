"""Category-to-tier mapping, per CLAUDE.md's PII taxonomy table.

Tiers reflect data provenance (where training data comes from), not
detection difficulty:
  - Tier 1: the 19 openpii-1m labels -- trained from ai4privacy's open data.
  - Tier 2: French-format gaps (SIRET, IBAN, NIR) -- trained from custom
    generators. SOCIALNUM (the dataset's label for what becomes NIR once
    checksum-patched, see decisions.md D003) is counted here rather than
    Tier 1, even though it's technically one of openpii-1m's 19 labels --
    the effort (custom generator, checksum validation) went into treating it
    as a Tier 2 problem, so per-category reporting reflects that.
  - Tier 3: contextual/coreferential PII -- no fixed label set yet, since
    the benchmark (Claude-generated, human-curated) doesn't exist yet as of
    week 1. get_tier() returns None for any label not yet known to either
    Tier 1 or Tier 2 -- callers should treat that as "not yet classified"
    rather than an error, since Tier 3's label set is still to be defined.
"""

# The 19 openpii-1m labels, as listed in CLAUDE.md's taxonomy table, minus
# SOCIALNUM (moved to Tier 2 -- see module docstring). GENDER and SEX are
# listed together as "GENDER/SEX" in CLAUDE.md but are two separate labels
# in the dataset schema.
TIER_1_LABELS = frozenset(
    {
        "GIVENNAME",
        "SURNAME",
        "DATE",
        "EMAIL",
        "TELEPHONENUM",
        "CITY",
        "STREET",
        "BUILDINGNUM",
        "ZIPCODE",
        "AGE",
        "TITLE",
        "GENDER",
        "SEX",
        "IDCARDNUM",
        "CREDITCARDNUMBER",
        "DRIVERLICENSENUM",
        "TAXNUM",
        "PASSPORTNUM",
    }
)

# SIRET and IBAN generators don't exist yet (deliberately deferred -- see
# the "let's drop SIRET and IBAN for now" conversation), but their label
# names are already known and belong in Tier 2's mapping regardless of
# whether training data for them exists yet.
TIER_2_LABELS = frozenset({"SOCIALNUM", "SIRET", "IBAN"})


def get_tier(label: str) -> int | None:
    """Look up which tier a PII category label belongs to.

    Args:
        label: a category label, e.g. "EMAIL" or "SOCIALNUM", matching the
            `label` field of a privacy_mask span dict.

    Returns:
        1 or 2 if the label is known to that tier. None if the label isn't
        in either set yet -- this includes all Tier 3 labels (not yet
        defined, benchmark doesn't exist yet) and any genuinely unrecognized
        label. Callers should decide how to handle None explicitly (e.g.
        the harness reports these under an "unclassified" bucket) rather
        than this function guessing or raising.
    """
    if label in TIER_1_LABELS:
        return 1
    if label in TIER_2_LABELS:
        return 2
    return None
