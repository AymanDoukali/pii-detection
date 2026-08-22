"""DVC pipeline entry point for the `merge_training_dataset` stage (see dvc.yaml).

Merges fr_tier1.parquet (openpii-1m-derived) with tier3_final.jsonl (the
TIER3/SIRET/IBAN/PII-free generated set) into the final training file,
data/generated/training_dataset.parquet.

Deliberately NOT responsible for producing tier3_final.jsonl itself -- that
file comes from a separate, manually-run, non-deterministic, paid-API
pipeline (generate_tier3_batch.py -> fix_failed_tier3_rounds.py ->
postprocess_tier3_batch.py -> topup_siret_iban.py -> merge_final_dataset.py)
that stays outside DVC's automatic reproduction (`dvc add`-tracked instead
of a pipeline stage -- see decisions.md). This stage only does the cheap,
deterministic, local part: combining two already-produced files.

Run via `dvc repro`, not directly.
"""

from pii_gateway.data.merge_training_data import build_final_training_dataset
from pii_gateway.paths import DATA_GENERATED_DIR


def main() -> None:
    """Merge both sources and write the final training parquet."""
    fr_tier1_path = DATA_GENERATED_DIR / "fr_tier1.parquet"
    tier3_final_path = DATA_GENERATED_DIR / "tier3_final.jsonl"
    output_path = DATA_GENERATED_DIR / "training_dataset.parquet"

    dataset = build_final_training_dataset(str(fr_tier1_path), str(tier3_final_path))
    dataset.to_parquet(str(output_path))

    print(f"Wrote {len(dataset)} rows to {output_path}")
    counts = {}
    for row in dataset:
        counts[row["source"]] = counts.get(row["source"], 0) + 1
    for source, count in sorted(counts.items()):
        print(f"  {source}: {count}")


if __name__ == "__main__":
    main()
