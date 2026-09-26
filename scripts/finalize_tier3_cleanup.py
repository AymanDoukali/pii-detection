"""Step 3: consolidate the TIER3 training-data cleanup (D011/D012).

Combines the two independent fix passes -- step 1 (258 mixed rows,
fix_tier3_mixed_invalid_spans.py) and step 2 (767 pure-invalid rows,
fix_tier3_pure_invalid_rows.py), both computed against the same original
tier3_processed.jsonl -- into one final file. Also drops line 594, found
during step 2's review to be written in Italian rather than French (an
unrelated generation-pipeline bug, owner decision: delete rather than
attempt to salvage or relabel).

Every other row (not touched by either fix pass) is carried over unchanged
from the original file.
"""

import json
from pathlib import Path

ORIGINAL_PATH = Path("data/generated/tier3_raw/tier3_processed.jsonl")
STEP1_PATH = Path("data/generated/tier3_raw/tier3_processed_step1_mixed_fixed.jsonl")
STEP2_PATH = Path("data/generated/tier3_raw/tier3_processed_step2_pure_invalid_fixed.jsonl")
OUTPUT_PATH = Path("data/generated/tier3_raw/tier3_processed_clean.jsonl")

DELETED_LINES = {594}  # non-French (Italian) row, found during step 2 review


def load(path: Path) -> list[dict]:
    """Load a jsonl file, one row per line, preserving order."""
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def main() -> None:
    """Merge step 1 + step 2 fixes onto the original, drop deleted rows, write output."""
    original = load(ORIGINAL_PATH)
    step1 = load(STEP1_PATH)
    step2 = load(STEP2_PATH)

    assert len(original) == len(step1) == len(step2), "row count mismatch between passes"

    final_rows = []
    for line_num, (orig_row, s1_row, s2_row) in enumerate(zip(original, step1, step2), start=1):
        if line_num in DELETED_LINES:
            continue
        # each fix pass only touches the rows in its own scope, and leaves
        # every other row byte-identical to `original` -- so whichever of
        # s1_row/s2_row differs from orig_row is the one carrying the fix.
        if s1_row != orig_row:
            final_rows.append(s1_row)
        elif s2_row != orig_row:
            final_rows.append(s2_row)
        else:
            final_rows.append(orig_row)

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with OUTPUT_PATH.open("w", encoding="utf-8") as f:
        for row in final_rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    print(f"Original rows: {len(original)}")
    print(f"Deleted rows: {len(DELETED_LINES)}")
    print(f"Final rows: {len(final_rows)}")
    print(f"Output written to {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
