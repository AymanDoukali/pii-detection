"""Schema and validation for LLM-generated TIER3/PII-free training examples.

Generation prompts ask each model for JSON Lines output (see the shared
prompt spec in orchestrator.py): one object per line, each with `text`,
`entities` (label/value/pattern_type), `document_type`, and `composition`.
Since this is untrusted LLM output, every field is validated -- both the
JSON shape itself (via pydantic) and semantic correctness a schema alone
can't express (e.g. an entity's `value` must actually appear in `text`,
since the offset-computation step downstream depends on that).

Validation is per-line, not per-response: a response with 19 good lines and
1 malformed one keeps the 19, rather than discarding the whole batch. A real
generation run showed this matters in practice -- a chunk of "failures" were
single-line issues (a stray casing/format slip, one hallucinated label)
inside otherwise-valid responses.
"""

import json

from pydantic import BaseModel, ValidationError

from pii_gateway.evaluation.tiers import TIER_1_LABELS, TIER_2_LABELS

TIER3_LABEL = "TIER3"
KNOWN_LABELS = TIER_1_LABELS | TIER_2_LABELS | {TIER3_LABEL}

# The four TIER3 pattern types agreed on this session -- see the shared
# generation prompt for their definitions.
KNOWN_PATTERN_TYPES = frozenset({"kinship", "anaphora", "back_reference", "quasi_identifier_combo"})

KNOWN_COMPOSITIONS = frozenset({"pure", "mixed", "pii_free"})


class GenerationValidationError(Exception):
    """Raised for one line's worth of parse/validation failure.

    Carries enough detail (which line, what went wrong) to be logged
    directly -- either to the diagnosis file (if every line in a response
    failed) or to the per-line skip log (if only some did).
    """


class GeneratedEntity(BaseModel):
    """One labeled span within a generated example, as produced by the LLM
    (no character offsets -- see the shared prompt: offsets are computed
    afterward via substring search, not trusted from model output).
    """

    label: str
    value: str
    pattern_type: str | None = None


class GeneratedExample(BaseModel):
    """One generated training example, matching the shared prompt's output
    contract for a single JSONL line.
    """

    text: str
    entities: list[GeneratedEntity]
    document_type: str
    composition: str


def _normalize_composition(raw_composition: str) -> str:
    """Map casing/punctuation variants (e.g. "PII-free", "Pii_Free") onto
    the canonical lowercase-underscore form before checking membership.

    A real generation run found models echoing the human-readable prose
    from the prompt ("PII-free") into the composition field verbatim,
    rather than the literal enum value ("pii_free") -- normalizing here is
    a defense-in-depth complement to fixing the prompt's wording, not a
    replacement for it.
    """
    return raw_composition.strip().lower().replace("-", "_").replace(" ", "_")


def _validate_example_semantics(example: GeneratedExample, line_number: int) -> GeneratedExample:
    """Checks pydantic's type-level validation can't express, normalizing
    casing where a normalized form is unambiguous.

    Returns:
        The same example, with `composition` and any entity `label`
        normalized to their canonical form in place.

    Raises:
        GenerationValidationError: on the first semantic problem found,
            naming the line number and the specific issue.
    """
    normalized_composition = _normalize_composition(example.composition)
    if normalized_composition not in KNOWN_COMPOSITIONS:
        raise GenerationValidationError(
            f"line {line_number}: unknown composition {example.composition!r}, "
            f"expected one of {sorted(KNOWN_COMPOSITIONS)}"
        )
    example.composition = normalized_composition

    # A "pii_free" example asserting zero PII is a factual claim, not just a
    # label -- getting this wrong (an example tagged PII-free that actually
    # contains an entity) would poison the one category meant to teach the
    # model restraint, so it's checked strictly rather than left to trust.
    if example.composition == "pii_free" and example.entities:
        raise GenerationValidationError(
            f"line {line_number}: composition is 'pii_free' but {len(example.entities)} "
            f"entities were included"
        )

    for entity in example.entities:
        normalized_label = entity.label.strip().upper()
        if normalized_label not in KNOWN_LABELS:
            raise GenerationValidationError(
                f"line {line_number}: unknown label {entity.label!r} (not in Tier 1/2/3)"
            )
        entity.label = normalized_label

        if entity.label == TIER3_LABEL:
            if entity.pattern_type not in KNOWN_PATTERN_TYPES:
                raise GenerationValidationError(
                    f"line {line_number}: TIER3 entity has invalid pattern_type "
                    f"{entity.pattern_type!r}, expected one of {sorted(KNOWN_PATTERN_TYPES)}"
                )
        elif entity.pattern_type is not None:
            raise GenerationValidationError(
                f"line {line_number}: pattern_type is only valid on TIER3 entities, "
                f"got it on a {entity.label!r} entity"
            )

        # The offset-computation step (next in the pipeline) locates each
        # entity by searching for `value` inside `text` -- if the model
        # hallucinated a value that isn't literally present, that step
        # would silently fail to find it. Catching it here, with the
        # exact bad value named, is far easier to diagnose than a missing
        # span discovered several steps later.
        if entity.value not in example.text:
            raise GenerationValidationError(
                f"line {line_number}: entity value {entity.value!r} "
                f"(label={entity.label}) is not a literal substring of the example text"
            )

    return example


def parse_generation_response(raw_content: str) -> tuple[list[GeneratedExample], list[str]]:
    """Parse and validate one model response's worth of JSONL output.

    Each line is validated independently: a line that fails to parse as
    JSON, fails schema validation, or fails a semantic check is skipped
    (its error recorded) rather than aborting the whole response -- the
    other, valid lines in the same response are still kept.

    Args:
        raw_content: the raw text returned by the model -- expected to be
            one JSON object per line, per the shared generation prompt.

    Returns:
        A (examples, skipped_line_errors) pair. `examples` are the lines
        that parsed and validated successfully, in order. `skipped_line_errors`
        is a human-readable description of every line that didn't, for the
        caller to log even when the round as a whole still counts as a
        (partial) success.

    Raises:
        GenerationValidationError: only if NOT A SINGLE line in the
            response produced a valid example -- i.e. there's nothing at
            all worth keeping from this round.
    """
    examples: list[GeneratedExample] = []
    skipped_line_errors: list[str] = []

    for line_number, line in enumerate(raw_content.strip().splitlines(), start=1):
        line = line.strip()
        if not line:
            continue

        try:
            raw_object = json.loads(line)
            example = GeneratedExample.model_validate(raw_object)
            example = _validate_example_semantics(example, line_number)
        except (json.JSONDecodeError, ValidationError, GenerationValidationError) as exc:
            skipped_line_errors.append(f"line {line_number}: {exc}")
            continue

        examples.append(example)

    if not examples:
        raise GenerationValidationError(
            f"response contained no valid JSONL lines ({len(skipped_line_errors)} line(s) skipped): "
            f"{'; '.join(skipped_line_errors[:3])}"
        )

    return examples, skipped_line_errors
