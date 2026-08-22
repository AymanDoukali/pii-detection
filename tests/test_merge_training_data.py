"""Tests for src/pii_gateway/data/merge_training_data.py."""

import json

from datasets import Dataset

from pii_gateway.data.merge_training_data import build_final_training_dataset


def _write_fr_tier1_parquet(path, rows: list[dict]) -> None:
    Dataset.from_list(rows).to_parquet(str(path))


def _write_tier3_final_jsonl(path, rows: list[dict]) -> None:
    with open(path, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def _sample_fr_tier1_row() -> dict:
    return {
        "source_text": "Jean habite a Paris",
        "privacy_mask": [{"label": "GIVENNAME", "start": 0, "end": 4, "value": "Jean", "label_index": 1}],
        "language": "fr",
        "region": "FR",
        "split": "train",
        "uid": "abc",
    }


def _sample_tier3_row(source_tag: str = "tier3_llm") -> dict:
    return {
        "source_text": "la soeur du patient est arrivee",
        "privacy_mask": [
            {"label": "TIER3", "start": 0, "end": 19, "value": "la soeur du patient", "pattern_type": "kinship"}
        ],
        "document_type": "courrier_administratif",
        "composition": "pure",
        "source": source_tag,
    }


def test_merges_both_sources(tmp_path):
    fr_tier1_path = tmp_path / "fr_tier1.parquet"
    tier3_final_path = tmp_path / "tier3_final.jsonl"
    _write_fr_tier1_parquet(fr_tier1_path, [_sample_fr_tier1_row()])
    _write_tier3_final_jsonl(tier3_final_path, [_sample_tier3_row()])

    merged = build_final_training_dataset(str(fr_tier1_path), str(tier3_final_path))

    assert len(merged) == 2


def test_only_minimal_columns_present(tmp_path):
    fr_tier1_path = tmp_path / "fr_tier1.parquet"
    tier3_final_path = tmp_path / "tier3_final.jsonl"
    _write_fr_tier1_parquet(fr_tier1_path, [_sample_fr_tier1_row()])
    _write_tier3_final_jsonl(tier3_final_path, [_sample_tier3_row()])

    merged = build_final_training_dataset(str(fr_tier1_path), str(tier3_final_path))

    assert set(merged.column_names) == {"source_text", "privacy_mask", "source"}


def test_fr_tier1_rows_tagged_openpii1m(tmp_path):
    fr_tier1_path = tmp_path / "fr_tier1.parquet"
    tier3_final_path = tmp_path / "tier3_final.jsonl"
    _write_fr_tier1_parquet(fr_tier1_path, [_sample_fr_tier1_row()])
    _write_tier3_final_jsonl(tier3_final_path, [_sample_tier3_row()])

    merged = build_final_training_dataset(str(fr_tier1_path), str(tier3_final_path))

    fr_row = next(row for row in merged if row["source_text"] == "Jean habite a Paris")
    assert fr_row["source"] == "openpii1m"


def test_tier3_rows_keep_their_own_source_tag(tmp_path):
    fr_tier1_path = tmp_path / "fr_tier1.parquet"
    tier3_final_path = tmp_path / "tier3_final.jsonl"
    _write_fr_tier1_parquet(fr_tier1_path, [_sample_fr_tier1_row()])
    _write_tier3_final_jsonl(
        tier3_final_path, [_sample_tier3_row("tier3_llm"), _sample_tier3_row("siret_iban_topup")]
    )

    merged = build_final_training_dataset(str(fr_tier1_path), str(tier3_final_path))

    tags_seen = {row["source"] for row in merged if row["source_text"] != "Jean habite a Paris"}
    assert tags_seen == {"tier3_llm", "siret_iban_topup"}


def test_privacy_mask_normalized_to_four_fields(tmp_path):
    fr_tier1_path = tmp_path / "fr_tier1.parquet"
    tier3_final_path = tmp_path / "tier3_final.jsonl"
    _write_fr_tier1_parquet(fr_tier1_path, [_sample_fr_tier1_row()])
    _write_tier3_final_jsonl(tier3_final_path, [_sample_tier3_row()])

    merged = build_final_training_dataset(str(fr_tier1_path), str(tier3_final_path))

    for row in merged:
        for span in row["privacy_mask"]:
            assert set(span.keys()) == {"label", "start", "end", "value"}


def test_span_values_preserved_after_normalization(tmp_path):
    fr_tier1_path = tmp_path / "fr_tier1.parquet"
    tier3_final_path = tmp_path / "tier3_final.jsonl"
    _write_fr_tier1_parquet(fr_tier1_path, [_sample_fr_tier1_row()])
    _write_tier3_final_jsonl(tier3_final_path, [_sample_tier3_row()])

    merged = build_final_training_dataset(str(fr_tier1_path), str(tier3_final_path))

    fr_row = next(row for row in merged if row["source_text"] == "Jean habite a Paris")
    span = fr_row["privacy_mask"][0]
    assert span == {"label": "GIVENNAME", "start": 0, "end": 4, "value": "Jean"}
