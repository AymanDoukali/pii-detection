"""Merges every generated source into the final training-ready file.

Combines:
- data/generated/tier3_raw/tier3_processed.jsonl   (LLM-sourced, from postprocess_tier3_batch.py)
- data/generated/tier3_raw/siret_iban_topup.jsonl   (template-sourced, from topup_siret_iban.py, if present)

into:
- data/generated/tier3_final.jsonl

Each row is tagged with a "source" field ("tier3_llm" or "siret_iban_topup")
naming which file it came from -- this is the last point where that
provenance is still known before the two get combined, and the eventual
DVC merge stage (combining this file with fr_tier1.parquet into the final
training corpus) needs it to tag ITS rows too.

This is the only script that writes the final file, and it always rebuilds
it fresh from both sources -- safe to rerun anytime either upstream file
changes (a new LLM batch, a re-run top-up). Each upstream generator owns
exactly one file and never touches another's; this script is where they
come together.

Run:
    python scripts/merge_final_dataset.py
"""

import json

from pii_gateway.paths import DATA_GENERATED_DIR

# Maps each source file's name to the "source" tag written onto every row
# read from it.
_SOURCE_FILES = {
    "tier3_processed.jsonl": "tier3_llm",
    "siret_iban_topup.jsonl": "siret_iban_topup",
}


def main() -> None:
    """Concatenate every available source file into the final output, tagged."""
    tier3_raw_dir = DATA_GENERATED_DIR / "tier3_raw"
    final_path = DATA_GENERATED_DIR / "tier3_final.jsonl"

    total_lines = 0
    with open(final_path, "w", encoding="utf-8") as output_file:
        for filename, source_tag in _SOURCE_FILES.items():
            source_path = tier3_raw_dir / filename
            if not source_path.exists():
                print(f"Skipping {source_path} (doesn't exist yet)")
                continue

            lines_from_this_source = 0
            with open(source_path, encoding="utf-8") as source_file:
                for line in source_file:
                    line = line.strip()
                    if not line:
                        continue
                    row = json.loads(line)
                    row["source"] = source_tag
                    output_file.write(json.dumps(row, ensure_ascii=False) + "\n")
                    lines_from_this_source += 1

            print(f"{source_path}: {lines_from_this_source} example(s)")
            total_lines += lines_from_this_source

    print(f"\nWrote {total_lines} total example(s) to {final_path}")


if __name__ == "__main__":
    main()
