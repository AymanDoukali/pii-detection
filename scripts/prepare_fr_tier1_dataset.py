"""DVC pipeline entry point for the `prepare_fr_dataset` stage (see dvc.yaml).

Run via `dvc repro`, not directly -- DVC is what tracks this script's
dependencies (source modules) and params (the seed) so it knows when the
output needs regenerating.
"""

import yaml

from pii_gateway.data.openpii1m import prepare_fr_dataset
from pii_gateway.paths import DATA_GENERATED_DIR


def main() -> None:
    """Build the patched FR training dataset and write it to parquet."""
    # params.yaml is DVC's convention for pipeline parameters -- dvc.yaml's
    # `params:` section tells DVC to watch this specific key for changes
    # (so it knows to re-run the stage if the seed changes), but the script
    # itself still has to read the file and pull the value out.
    with open("params.yaml") as params_file:
        params = yaml.safe_load(params_file)
    seed = params["prepare_fr_dataset"]["seed"]

    dataset = prepare_fr_dataset(seed=seed)

    output_path = DATA_GENERATED_DIR / "fr_tier1.parquet"
    output_path.parent.mkdir(parents=True, exist_ok=True)

    # Dataset.to_parquet() writes the Arrow-backed dataset straight to a
    # single parquet file, including the nested privacy_mask column (a
    # list-of-structs) -- parquet supports nested types natively, no manual
    # flattening needed.
    dataset.to_parquet(str(output_path))

    print(f"Wrote {len(dataset)} rows to {output_path}")


if __name__ == "__main__":
    main()
