"""Tops up SIRET/IBAN counts using the template-based generator (no API
calls, deterministic, no failure mode).

Counts how many SIRET/IBAN spans exist in the LLM-sourced
data/generated/tier3_raw/tier3_processed.jsonl, computes the shortfall
against the target floor (1,000 each by default), and writes exactly that
many new examples to its OWN file:
data/generated/tier3_raw/siret_iban_topup.jsonl.

This file is deliberately separate from tier3_processed.jsonl -- an earlier
version appended top-up examples directly into that file, which
scripts/postprocess_tier3_batch.py then silently wiped out the next time it
ran (it always rebuilds tier3_processed.jsonl from scratch from the raw LLM
output, with no way to know a second generator had also written into it).
Two generators, two files: this script fully rewrites its own output every
run (safe/idempotent to rerun anytime), and never touches the other file.
Run scripts/merge_final_dataset.py to combine both into the final file used
downstream.

Run:
    python scripts/topup_siret_iban.py
    python scripts/topup_siret_iban.py --siret-target 1000 --iban-target 1000 --seed 42
"""

import argparse
import json
import random
from collections import Counter
from pathlib import Path

from pii_gateway.generators.template_topup import generate_topup_examples
from pii_gateway.paths import DATA_GENERATED_DIR


def parse_args() -> argparse.Namespace:
    """Command-line arguments for this script."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--siret-target", type=int, default=1000, help="Target total SIRET span count.")
    parser.add_argument("--iban-target", type=int, default=1000, help="Target total IBAN span count.")
    parser.add_argument("--seed", type=int, default=42, help="Seeds the SIRET/IBAN value generation.")
    return parser.parse_args()


def _count_labels(path: Path) -> Counter:
    """Count every privacy_mask label in a processed JSONL file."""
    counts: Counter = Counter()
    if not path.exists():
        return counts
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            for span in row["privacy_mask"]:
                counts[span["label"]] += 1
    return counts


def main() -> None:
    """Count the LLM-sourced file, compute the shortfall, (re)write the top-up file."""
    args = parse_args()
    rng = random.Random(args.seed)

    tier3_raw_dir = DATA_GENERATED_DIR / "tier3_raw"
    llm_processed_path = tier3_raw_dir / "tier3_processed.jsonl"
    topup_path = tier3_raw_dir / "siret_iban_topup.jsonl"

    if not llm_processed_path.exists():
        raise SystemExit(f"{llm_processed_path} does not exist -- run scripts/postprocess_tier3_batch.py first.")

    # Only the LLM-sourced file's counts matter here -- this script always
    # regenerates its own output fresh (below), so counting its own
    # previous output would double-count and undershoot on a rerun.
    llm_counts = _count_labels(llm_processed_path)
    current_siret = llm_counts.get("SIRET", 0)
    current_iban = llm_counts.get("IBAN", 0)

    siret_needed = max(0, args.siret_target - current_siret)
    iban_needed = max(0, args.iban_target - current_iban)

    print(f"LLM-sourced counts: SIRET={current_siret}, IBAN={current_iban}")
    print(f"Targets: SIRET={args.siret_target}, IBAN={args.iban_target}")
    print(f"Top-up needed: SIRET={siret_needed}, IBAN={iban_needed}")

    topup_examples = generate_topup_examples(siret_needed, iban_needed, rng)

    with open(topup_path, "w", encoding="utf-8") as f:
        for example in topup_examples:
            f.write(json.dumps(example, ensure_ascii=False) + "\n")

    print(f"Wrote {len(topup_examples)} example(s) to {topup_path}")
    print("Run scripts/merge_final_dataset.py to combine with the LLM-sourced file.")


if __name__ == "__main__":
    main()
