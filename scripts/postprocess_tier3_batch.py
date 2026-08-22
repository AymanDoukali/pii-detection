"""Post-processes the raw generated batch into training-ready records.

Reads data/generated/tier3_raw/tier3_examples.jsonl (written by
generate_tier3_batch.py / fix_failed_tier3_rounds.py), computes character
offsets for every entity, replaces SIRET/IBAN placeholder values with real
valid-checksum ones, and writes the result to
data/generated/tier3_raw/tier3_processed.jsonl.

Any example that can't be safely converted (an entity value that can't be
located unambiguously in its text) is skipped and logged to
data/generated/tier3_raw/postprocess_failures.jsonl -- the diagnosis file
for this step. Since a postprocessing failure means the raw example itself
is malformed (not a transient API issue), there's no "fix" script for this
one: the fix is to look at what broke and, if it recurs, tighten the
generation prompt or schema validation, or just regenerate more of that
composition/model to make up the shortfall.

Run:
    python scripts/postprocess_tier3_batch.py
"""

import argparse
import json
import random

from pii_gateway.generators.eden_ai.postprocessing import (
    PostprocessingError,
    postprocess_example,
)
from pii_gateway.generators.eden_ai.schema import GeneratedExample
from pii_gateway.paths import DATA_GENERATED_DIR


def parse_args() -> argparse.Namespace:
    """Command-line arguments for this script."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--seed", type=int, default=42,
        help="Seeds the SIRET/IBAN generators -- fixed by default so a rerun over the same input is reproducible.",
    )
    return parser.parse_args()


def main() -> None:
    """Read the raw batch, post-process every example, write the results."""
    args = parse_args()
    rng = random.Random(args.seed)

    input_dir = DATA_GENERATED_DIR / "tier3_raw"
    input_path = input_dir / "tier3_examples.jsonl"
    output_path = input_dir / "tier3_processed.jsonl"
    failures_path = input_dir / "postprocess_failures.jsonl"

    if not input_path.exists():
        raise SystemExit(f"{input_path} does not exist -- run scripts/generate_tier3_batch.py first.")

    processed_count = 0
    failed_count = 0

    with (
        open(input_path, encoding="utf-8") as raw_file,
        open(output_path, "w", encoding="utf-8") as output_file,
        open(failures_path, "w", encoding="utf-8") as failures_file,
    ):
        for line_number, line in enumerate(raw_file, start=1):
            line = line.strip()
            if not line:
                continue

            raw_record = json.loads(line)
            example = GeneratedExample.model_validate(raw_record)

            try:
                processed = postprocess_example(example, rng)
            except PostprocessingError as exc:
                failed_count += 1
                failures_file.write(
                    json.dumps({"line_number": line_number, "raw_example": raw_record, "error": str(exc)})
                    + "\n"
                )
                continue

            output_file.write(json.dumps(processed, ensure_ascii=False) + "\n")
            processed_count += 1

    print(f"Processed {processed_count} example(s) -> {output_path}")
    if failed_count:
        print(f"{failed_count} example(s) could not be post-processed -- see {failures_path}")
    else:
        print("No post-processing failures.")


if __name__ == "__main__":
    main()
