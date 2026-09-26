"""Step 1 of the TIER3 training-data cleanup (see D011/D012, decisions.md).

Fixes only the 258 rows in tier3_processed.jsonl that carry BOTH an invalid
TIER3 span (pattern_type anaphora/back_reference, rejected as PII targets
per D011) AND at least one other valid span (another TIER3 pattern_type, or
a Tier 1/2 label like SIRET/IBAN/DATE/EMAIL). The 767 rows where the invalid
span is the ONLY span are deliberately left untouched here -- owner's
decision was to handle these 258 first; the pure-invalid rows are relabeled
pii_free in a later pass.

What "fixing" means for a qualifying row:
  1. Drop the invalid span(s) from privacy_mask, keep every valid span as-is
     (offsets untouched -- we never re-shift indices of spans we keep).
  2. Recompute `composition` from what's left: "pure" if every remaining
     span is label TIER3, "mixed" if a non-TIER3 label is present among the
     remaining spans.

Output is NOT written over the DVC-tracked tier3_processed.jsonl. It goes to
a sibling file plus a markdown diagnosis report, so the owner can review
before promoting it (same pattern as scripts/curate_tier3_benchmark.py).
"""

import json
from pathlib import Path

INPUT_PATH = Path("data/generated/tier3_raw/tier3_processed.jsonl")
OUTPUT_PATH = Path("data/generated/tier3_raw/tier3_processed_step1_mixed_fixed.jsonl")
REPORT_PATH = Path("writeup/tier3_training_cleanup_step1_report.md")

INVALID_PATTERN_TYPES = {"anaphora", "back_reference"}


def fix_row(row: dict) -> tuple[dict, dict | None]:
    """Return (possibly-modified row, diagnosis entry or None if untouched).

    A diagnosis entry is only produced for rows that qualify for this pass
    (invalid span + at least one other valid span present).
    """
    masks = row.get("privacy_mask", [])
    invalid_spans = [m for m in masks if m.get("pattern_type") in INVALID_PATTERN_TYPES]
    valid_spans = [m for m in masks if m.get("pattern_type") not in INVALID_PATTERN_TYPES]

    # Not a qualifying row: either no invalid span, or invalid-only (handled later).
    if not invalid_spans or not valid_spans:
        return row, None

    old_composition = row.get("composition")
    remaining_labels = {m.get("label") for m in valid_spans}
    new_composition = "pure" if remaining_labels == {"TIER3"} else "mixed"

    fixed_row = dict(row)
    fixed_row["privacy_mask"] = valid_spans
    fixed_row["composition"] = new_composition

    diagnosis = {
        "source_text_excerpt": row.get("source_text", "")[:80],
        "dropped_spans": [
            {"value": m.get("value"), "pattern_type": m.get("pattern_type")}
            for m in invalid_spans
        ],
        "kept_labels": sorted(remaining_labels),
        "old_composition": old_composition,
        "new_composition": new_composition,
    }
    return fixed_row, diagnosis


def main() -> None:
    """Read tier3_processed.jsonl, apply fix_row to every line, write output + report."""
    diagnoses = []
    fixed_rows = []

    with INPUT_PATH.open(encoding="utf-8") as f:
        for line_num, line in enumerate(f, start=1):
            row = json.loads(line)
            fixed_row, diagnosis = fix_row(row)
            fixed_rows.append(fixed_row)
            if diagnosis is not None:
                diagnosis["line"] = line_num
                diagnoses.append(diagnosis)

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with OUTPUT_PATH.open("w", encoding="utf-8") as f:
        for row in fixed_rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    composition_shift = {}
    for d in diagnoses:
        key = (d["old_composition"], d["new_composition"])
        composition_shift[key] = composition_shift.get(key, 0) + 1

    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with REPORT_PATH.open("w", encoding="utf-8") as f:
        f.write("# TIER3 training-data cleanup — step 1 (mixed rows)\n\n")
        f.write(f"Input: `{INPUT_PATH}`\n")
        f.write(f"Output: `{OUTPUT_PATH}` (NOT yet promoted over the DVC-tracked file)\n\n")
        f.write(f"Rows fixed: {len(diagnoses)}\n\n")
        f.write("## Composition relabeling summary\n\n")
        f.write("| old -> new | count |\n|---|---|\n")
        for (old, new), count in sorted(composition_shift.items(), key=lambda x: -x[1]):
            f.write(f"| {old} -> {new} | {count} |\n")
        f.write("\n## Per-row detail\n\n")
        for d in diagnoses:
            dropped = ", ".join(f"{s['pattern_type']}:{s['value']!r}" for s in d["dropped_spans"])
            f.write(
                f"- line {d['line']}: dropped [{dropped}]; kept {d['kept_labels']}; "
                f"composition {d['old_composition']} -> {d['new_composition']}; "
                f"excerpt: {d['source_text_excerpt']!r}...\n"
            )

    print(f"Rows fixed: {len(diagnoses)}")
    print(f"Output written to {OUTPUT_PATH}")
    print(f"Report written to {REPORT_PATH}")


if __name__ == "__main__":
    main()
