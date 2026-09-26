# TIER3 training-data cleanup — final summary

Context: D011/D012 (decisions.md) rejected `anaphora`/`back_reference` as
TIER3 targets. 1,111 of 2,567 TIER3 training rows in `tier3_processed.jsonl`
carried only these invalid spans and needed fixing before the next
training run.

## What was done

1. **258 rows** with an invalid span *and* another valid span alongside it:
   invalid span stripped, valid span(s) kept, `composition` recomputed
   (`pure` if only TIER3 spans remain, `mixed` otherwise).
   Script: `scripts/fix_tier3_mixed_invalid_spans.py`.
   Report: `writeup/tier3_training_cleanup_step1_report.md`.

2. **767 rows** where the invalid span was the *only* span: read
   individually (100% coverage across three review passes, not a single
   unexamined rule) rather than blanket-relabeled `pii_free`. 289 rows kept
   real PII the rule would have missed (salutation surnames, bare first
   names in greetings/sign-offs/kinship phrases, calendar dates, a SIRET,
   two IBANs, a phone number, one full postal address). 478 rows were
   genuinely `pii_free` after stripping the invalid span. 1 row (line 594)
   was found to be written in Italian, not French — an unrelated
   generation-pipeline bug, deleted per owner decision rather than fixed.
   Script: `scripts/fix_tier3_pure_invalid_rows.py`.
   Report: `writeup/tier3_training_cleanup_step2_report.md`.

3. **Consolidation**: both fixes merged onto the original file, the
   Italian row dropped. Script: `scripts/finalize_tier3_cleanup.py`.
   Output: `data/generated/tier3_raw/tier3_processed_clean.jsonl`
   (3,893 rows, down from 3,894).

## Final composition

- `pii_free`: 2,003 (was 1,526 — the D006 floor, reinforced as intended)
- `mixed`: 1,092
- `pure`: 798
- `pattern_type` on remaining TIER3 spans: `kinship` 1,146, `quasi_identifier_combo`
  310 — `anaphora`/`back_reference` fully gone, as D011 required.

## Known residual limitations

- Detection was regex-based, refined iteratively against what was actually
  found while reading — not a formal NER pass. Internal case/dossier
  numbers ("numéro de dossier 45678") were deliberately left unannotated:
  they aren't SIRET/IBAN/NIR/IDCARDNUM format and aren't part of this
  project's Tier 1/2 taxonomy.
- An earlier version of this cleanup flagged what looked like mojibake in
  `source_text` (`�` in place of accented characters) as a data bug. It
  wasn't one: the underlying UTF-8 bytes were always correct (verified via
  `ord()` on the flagged characters, e.g. `0xe9` = `é`) — the garbling was
  an artifact of printing to a `cp1252` terminal during review, not
  present in the actual data or in any span value written to
  `tier3_processed_clean.jsonl`.

## Not yet done (still pending, per D012)

- `SENSITIVE_ATTR` (Tier 2) has no training data yet.
- Replacement TIER3 rows to make up for the volume lost by the
  anaphora/back_reference cleanup are not yet generated.
- `tier3_processed_clean.jsonl` has **not** been promoted over the
  DVC-tracked `tier3_processed.jsonl`, and `merge_final_dataset.py` has not
  been re-run against it yet — both await owner sign-off on this cleanup.
