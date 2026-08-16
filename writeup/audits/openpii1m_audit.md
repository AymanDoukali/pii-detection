# Week 1 audit — ai4privacy/pii-masking-openpii-1m

**Date:** 2026-08-16
**Source notebook:** `notebooks/lab/openpii1m_audit.ipynb` (gitignored — this
file is the tracked record of the findings; see CLAUDE.md's "nothing
critical-path lives only in a notebook").

## License

`cc-by-4.0` (Creative Commons Attribution 4.0 International). Permits
commercial use with attribution. No blocker for this project.

## Schema

Columns: `source_text`, `masked_text`, `privacy_mask` (list of
`{label, start, end, value, label_index}` span dicts), `language` (2-letter
code), `region` (2-letter country code), `script`, `split`, `uid`,
`mbert_tokens`, `mbert_token_classes`. 1.43M rows total (1.14M train / 285K
validation) across 23 languages / 29 regions.

**Important distinction found during the audit:** `language == "fr"` is
*not* the right filter for "French-format PII." French is spoken in France,
Canada, and Switzerland, and the dataset reflects that: among
`language == "fr"` rows, the region split is roughly even three ways —
FR 43,877 / CA 43,874 / CH 43,422. Only the `region == "FR"` subset uses
French national identifier formats (NIR, French address/phone conventions,
etc.). `region == "FR"` is the correct filter for all French-specific work
going forward, not `language`.

## FR-locale volume

`region == "FR"`: **43,877 rows** total — 35,238 train / 8,639 validation.

## SOCIALNUM checksum validity

8,420 `SOCIALNUM`-labeled spans extracted from the FR rows' `privacy_mask`
field. Validated against the INSEE NIR mod-97 checksum rule
(`src/pii_gateway/generators/checksums.py::is_valid_nir`):

| Bucket | Count | % |
|---|---|---|
| Valid | 66 | 0.8% |
| Invalid | 8,184 | 97.2% |
| Unhandled (overseas département, e.g. 971) | 170 | 2.0% |
| Malformed (not a 15-digit-shaped value) | 0 | 0.0% |

**Interpretation:** if SOCIALNUM values were generated without applying the
real NIR checksum rule (i.e. the 2-digit clé is effectively uncorrelated
with the rest of the number), the "valid" rate would land around
**1/97 ≈ 1.03%** by pure chance — any given 2-digit clé matches the true
checksum that often at random. The observed 0.8% is consistent with that
baseline, not with a population of mostly-real, checksum-computed NIRs. This
indicates the dataset's SOCIALNUM values for FR rows are synthetic numbers
that do not implement the INSEE checksum — consistent with the dataset being
fully synthetic (owner's read, confirmed by this analysis).

## Conclusion

Per CLAUDE.md: *"NIR generator only if the week-1 audit shows FR SOCIALNUM
lacks valid checksums."* It does. **A custom NIR generator is needed** for
Tier 2 training data. See `decisions.md` D003.

## Known limitation

The "unhandled" bucket (overseas départements, dept codes 971–988) uses a
different digit layout than what `is_valid_nir()` currently implements —
those 170 spans were excluded from the valid/invalid tally rather than
guessed at. Not material to the conclusion above (170/8,420 ≈ 2%), but worth
knowing if this function is extended later.
