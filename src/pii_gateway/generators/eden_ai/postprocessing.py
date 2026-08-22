"""Converts raw generated examples into training-ready records.

Two transformations, per example:
1. Offset computation -- generation prompts intentionally never ask a model
   for character offsets (LLMs are unreliable at exact character counting,
   especially in French with accented characters). Instead, each entity
   carries only its literal text `value`, and this module locates it in
   `text` via substring search to compute `start`/`end`.
2. Checksum substitution -- SIRET/IBAN entities carry a plausible-*looking*
   value the model made up, not a real checksum-valid one (also asked for
   deliberately, since LLMs can't reliably compute Luhn/mod-97 checksums
   either). This module splices in a real, valid-checksum value in its
   place, shifting every later span's offsets by the resulting length
   difference -- the same offset-safe replacement pattern used by
   replace_socialnum_spans() in data/openpii1m.py.

Output records match the `{source_text, privacy_mask, ...}` shape used
elsewhere in this repo (e.g. fr_tier1.parquet), so this batch can be merged
into the training set directly.
"""

import random

from pii_gateway.generators.checksums.iban import generate_iban
from pii_gateway.generators.checksums.siret import generate_siret
from pii_gateway.generators.eden_ai.schema import GeneratedExample

# Labels whose value needs replacing with a real, checksum-valid one rather
# than just having its offset located.
_CHECKSUMMED_LABELS = {"SIRET", "IBAN"}


class PostprocessingError(Exception):
    """Raised when a raw example can't be safely converted -- currently,
    only when an entity's value can't be located unambiguously in the text.
    Callers should treat this the same way as a generation failure: log it
    to a diagnosis file and move on, not crash the whole batch.
    """


def _resolve_offsets(example: GeneratedExample) -> list[dict]:
    """Locate each entity's value in the text, in order, sorted left to right.

    Picks non-overlapping occurrences: if a value appears more than once
    (or two different entity values overlap), each entity claims the first
    occurrence that doesn't collide with one already claimed, rather than
    naively taking the first match for everything and risking two entities
    resolving to the same span.

    Raises:
        PostprocessingError: if any entity has no non-overlapping occurrence
            left to claim.
    """
    occupied: list[tuple[int, int]] = []
    resolved: list[dict] = []

    for entity in example.entities:
        search_start = 0
        found_start: int | None = None

        while True:
            index = example.text.find(entity.value, search_start)
            if index == -1:
                break
            end = index + len(entity.value)
            overlaps_existing = any(
                index < occupied_end and end > occupied_start
                for occupied_start, occupied_end in occupied
            )
            if not overlaps_existing:
                found_start = index
                break
            search_start = index + 1

        if found_start is None:
            raise PostprocessingError(
                f"could not find a non-overlapping occurrence of {entity.value!r} "
                f"(label={entity.label}) in text {example.text!r}"
            )

        end = found_start + len(entity.value)
        occupied.append((found_start, end))
        resolved.append(
            {
                "label": entity.label,
                "start": found_start,
                "end": end,
                "value": entity.value,
                "pattern_type": entity.pattern_type,
            }
        )

    # Left-to-right order matches the convention used elsewhere in this repo
    # (e.g. replace_socialnum_spans) for presenting/processing spans.
    resolved.sort(key=lambda span: span["start"])
    return resolved


def _substitute_checksummed_values(
    text: str, spans: list[dict], rng: random.Random
) -> tuple[str, list[dict]]:
    """Replace SIRET/IBAN placeholder values with real, valid-checksum ones.

    Splices the new value into `text` at each span's (already-shifted)
    position, and grows/shrinks a running offset delta by the length
    difference so every later span keeps pointing at the right characters --
    identical logic to replace_socialnum_spans() in data/openpii1m.py,
    reused here for the same reason: a generated value's length may differ
    from a real checksum-valid value's length (e.g. the LLM's placeholder
    IBAN may not match our generator's formatting exactly).
    """
    offset_delta = 0
    new_spans: list[dict] = []

    for span in spans:
        span = dict(span)
        span["start"] += offset_delta
        span["end"] += offset_delta

        if span["label"] in _CHECKSUMMED_LABELS:
            new_value = generate_siret(rng) if span["label"] == "SIRET" else generate_iban(rng)
            old_length = span["end"] - span["start"]

            text = text[: span["start"]] + new_value + text[span["end"] :]

            offset_delta += len(new_value) - old_length
            span["end"] = span["start"] + len(new_value)
            span["value"] = new_value

        new_spans.append(span)

    return text, new_spans


def postprocess_example(example: GeneratedExample, rng: random.Random) -> dict:
    """Convert one raw generated example into a training-ready record.

    Args:
        example: a validated GeneratedExample (see eden_ai.schema).
        rng: seeded random.Random, passed through to the SIRET/IBAN
            generators for reproducibility.

    Returns:
        A dict shaped like {"source_text", "privacy_mask", "document_type",
        "composition"} -- privacy_mask entries have {"label", "start",
        "end", "value"}, plus "pattern_type" on TIER3 spans only.

    Raises:
        PostprocessingError: if any entity's value can't be located in the
            text (see _resolve_offsets).
    """
    spans = _resolve_offsets(example)
    text, spans = _substitute_checksummed_values(example.text, spans, rng)

    # pattern_type is TIER3-only metadata layered on top of the existing
    # privacy_mask span shape used elsewhere in this repo (label/start/end/
    # value) -- drop the key entirely rather than keep it as None, so
    # non-TIER3 spans stay identical in shape to fr_tier1.parquet's.
    for span in spans:
        if span["pattern_type"] is None:
            del span["pattern_type"]

    return {
        "source_text": text,
        "privacy_mask": spans,
        "document_type": example.document_type,
        "composition": example.composition,
    }
