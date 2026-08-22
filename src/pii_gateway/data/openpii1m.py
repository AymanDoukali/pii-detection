"""Data prep for the ai4privacy/pii-masking-openpii-1m French subset.

Produces the Tier 1 (+ patched Tier 2 NIR) training dataset: every
region=="FR" row from openpii-1m, with each SOCIALNUM span replaced by a
freshly generated, valid-checksum NIR. Per decisions.md D003, the dataset's
own SOCIALNUM values don't implement the real INSEE checksum (the week-1
audit found only 0.8% pass -- consistent with random chance), so training on
them as-is would teach the model (and any downstream checksum-validation
rule) a wrong or nonexistent pattern.
"""

import random

from datasets import Dataset, concatenate_datasets, load_dataset

from pii_gateway.generators.checksums.nir import generate_nir
from pii_gateway.paths import HF_HOME_DIR

DATASET_NAME = "ai4privacy/pii-masking-openpii-1m"

# ai4privacy's own precomputed mBERT tokenization + BIO labels, aligned to
# the ORIGINAL source_text. Once a SOCIALNUM span is spliced with a new
# value, these arrays no longer correspond to the edited text (different
# subword token count, stale labels) -- and this project trains CamemBERT,
# not mBERT, so they'd need recomputing from scratch against our own
# tokenizer regardless. Dropped here rather than shipping stale metadata.
_COLUMNS_TO_DROP = ["mbert_tokens", "mbert_token_classes"]

# The four separator styles actually observed in the openpii-1m SOCIALNUM
# data during the week-1 audit (plain, dash, space, dot) -- sampling one at
# random per replacement keeps the patched dataset's surface variety similar
# to what real French documents/forms show.
_SEPARATORS = ("", "-", " ", ".")


def load_fr_rows() -> Dataset:
    """Load every region=="FR" row from openpii-1m, train+validation combined.

    Returns:
        A single Dataset (train and validation rows concatenated). The
        original `split` column is preserved so callers can still separate
        them again later if needed.
    """
    dataset = load_dataset(
        DATASET_NAME,
        cache_dir=str(HF_HOME_DIR / "datasets"),
    )

    # .filter() on each split individually, then concatenate_datasets()
    # glues the resulting (schema-identical) Datasets into one -- simpler
    # than trying to filter across a DatasetDict directly, and keeps the
    # per-split filtering explicit and easy to follow.
    fr_splits = [split.filter(lambda row: row["region"] == "FR") for split in dataset.values()]
    return concatenate_datasets(fr_splits)


def replace_socialnum_spans(row: dict, rng: random.Random) -> dict:
    """Replace every SOCIALNUM span in one row with a fresh, valid NIR.

    Splices the new value into `source_text` at the span's original
    character offsets, and shifts the start/end of every later span in the
    same row by the resulting length difference. Without that shift, any
    span recorded after a SOCIALNUM whose replacement has a different length
    than the original would end up pointing at the wrong characters --
    silently corrupting every other label in that row, not just the NIR.

    Args:
        row: one dataset row (a dict with `source_text` and `privacy_mask`,
            the latter a list of {"label", "start", "end", "value", ...}
            span dicts, as returned by the HF `datasets` library).
        rng: a seeded random.Random, passed through to generate_nir() so
            regenerating the whole dataset from the same seed is
            byte-for-byte reproducible (required for DVC to treat this as a
            reproducible pipeline stage).

    Returns:
        A new row dict (the input `row` is not mutated) with `source_text`
        and `privacy_mask` updated. Spans with other labels are unchanged
        except for any offset shift caused by an earlier SOCIALNUM
        replacement in the same row.
    """
    source_text = row["source_text"]

    # Process spans left-to-right by start position so the running
    # offset_delta (accumulated from any earlier replacement in this row) is
    # always correct by the time we reach each subsequent span. The input
    # order from the dataset already looked sorted in practice, but sorting
    # explicitly makes that a guarantee rather than an assumption.
    spans = sorted(row["privacy_mask"], key=lambda span: span["start"])

    offset_delta = 0
    new_spans = []
    for span in spans:
        span = dict(span)
        span["start"] += offset_delta
        span["end"] += offset_delta

        if span["label"] == "SOCIALNUM":
            new_value = generate_nir(rng=rng, separator=rng.choice(_SEPARATORS))
            old_length = span["end"] - span["start"]

            source_text = source_text[: span["start"]] + new_value + source_text[span["end"] :]

            offset_delta += len(new_value) - old_length
            span["end"] = span["start"] + len(new_value)
            span["value"] = new_value

        new_spans.append(span)

    new_row = dict(row)
    new_row["source_text"] = source_text
    new_row["privacy_mask"] = new_spans
    return new_row


def prepare_fr_dataset(seed: int) -> Dataset:
    """Build the full patched FR training dataset.

    Args:
        seed: seeds NIR generation. Re-running with the same seed produces
            byte-identical output, which is what lets DVC treat this
            pipeline stage as reproducible rather than re-running it on
            every `dvc repro` regardless of whether anything changed.

    Returns:
        The FR-region rows from openpii-1m with SOCIALNUM spans patched to
        valid-checksum NIRs, and the stale mbert_* columns dropped.
    """
    rng = random.Random(seed)
    fr_rows = load_fr_rows()

    # .map() defaults to a single process (num_proc=1), applying the
    # function to rows in order -- important here, not just an efficiency
    # detail: replace_socialnum_spans() draws from a single shared `rng`
    # across calls, so reproducibility depends on rows being processed
    # strictly in sequence. Do not add num_proc>1 to this call without
    # rethinking the RNG handling (e.g. one seeded Random per shard).
    fr_rows = fr_rows.map(lambda row: replace_socialnum_spans(row, rng))

    fr_rows = fr_rows.remove_columns(_COLUMNS_TO_DROP)
    return fr_rows
