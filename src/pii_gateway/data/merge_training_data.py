"""Merges the openpii-1m-derived training set with the TIER3/SIRET/IBAN/
PII-free generated set into one final training file.

The two sources are reconciled to a minimal common schema (`source_text`,
`privacy_mask`, `source`) rather than a sparse union-with-nulls: each side
carries its own extra metadata that doesn't apply to the other
(openpii-1m's `language`/`region`/`split`/`uid`; the generated set's
`document_type`/`composition`), and none of it is needed to train on
`source_text`/`privacy_mask`. That metadata isn't lost -- it's just not
duplicated into this merged file, since it's still inspectable in each
source's own file if ever needed for tier-specific analysis.

`privacy_mask` entries are normalized the same way, to
{label, start, end, value} only -- openpii-1m's `label_index` and the
generated set's `pattern_type` are dropped from this merged file for the
same reason.
"""

from datasets import Dataset, concatenate_datasets, load_dataset


def _normalize_privacy_mask(privacy_mask: list[dict]) -> list[dict]:
    """Strip each span down to the four fields every source has in common."""
    return [
        {"label": span["label"], "start": span["start"], "end": span["end"], "value": span["value"]}
        for span in privacy_mask
    ]


def _project(dataset: Dataset, source_tag: str | None) -> Dataset:
    """Reduce a dataset to the minimal common schema.

    Args:
        dataset: the source dataset, with at least `source_text` and
            `privacy_mask` columns.
        source_tag: the constant value to tag every row's `source` column
            with (e.g. "openpii1m"). Pass None when the dataset already has
            its own per-row `source` column (as tier3_final.jsonl does,
            tagged by scripts/merge_final_dataset.py) to preserve it as-is
            rather than overwriting it with one constant value.
    """

    # Rebuilt via plain Python + Dataset.from_list() rather than .map(),
    # deliberately. .map() turned out to keep consulting the ORIGINAL
    # dataset's Features as a casting hint for any output column sharing
    # its name -- even with remove_columns=dataset.column_names, the
    # resulting privacy_mask column still carried the source's original
    # struct type (label_index or pattern_type still defined), which is
    # exactly the mismatch concatenate_datasets rejects. Going through
    # plain Python objects and Dataset.from_list() sidesteps that: the new
    # schema is inferred purely from the dicts we hand it, with no
    # remaining tie to either source's original Features.
    rows = [
        {
            "source_text": row["source_text"],
            "privacy_mask": _normalize_privacy_mask(row["privacy_mask"]),
            "source": source_tag if source_tag is not None else row["source"],
        }
        for row in dataset
    ]
    return Dataset.from_list(rows)


def build_final_training_dataset(fr_tier1_path: str, tier3_final_path: str) -> Dataset:
    """Load both sources, reconcile schemas, and concatenate them.

    Args:
        fr_tier1_path: path to fr_tier1.parquet (openpii-1m-derived, Tier 1
            + checksum-patched NIR).
        tier3_final_path: path to tier3_final.jsonl (TIER3/SIRET/IBAN/
            PII-free generated set; each row already carries its own
            `source` tag, written by scripts/merge_final_dataset.py).

    Returns:
        One Dataset with exactly the columns {source_text, privacy_mask, source}.
    """
    fr_tier1 = load_dataset("parquet", data_files=fr_tier1_path, split="train")
    fr_tier1 = _project(fr_tier1, source_tag="openpii1m")

    tier3_final = load_dataset("json", data_files=tier3_final_path, split="train")
    tier3_final = _project(tier3_final, source_tag=None)

    return concatenate_datasets([fr_tier1, tier3_final])
