"""Builds the round plan for TIER3 + PII-free generation.

Turns the session's agreed targets (1,500 pure TIER3 + 1,500 mixed + 1,500
PII-free examples, 20 per round, distributed across whatever models the
caller provides and rotated across document types / TIER3 pattern types for
variety) into a concrete list of RoundSpecs the orchestrator can run.
PII-free rounds reuse the exact same pipeline (orchestrator, schema
validation, diagnosis/fix flow) as TIER3 rounds -- only the composition
differs.
"""

import math
import uuid
from itertools import cycle

from pii_gateway.generators.eden_ai.orchestrator import RoundSpec
from pii_gateway.generators.eden_ai.schema import KNOWN_PATTERN_TYPES

# The four document types from the shared generation prompt.
DOCUMENT_TYPES = ("email_professionnel", "courrier_administratif", "note_rh", "compte_rendu_medical")


def _rounds_needed(target: int, examples_per_round: int) -> int:
    """Round count that meets or exceeds `target`, given `examples_per_round`."""
    return math.ceil(target / examples_per_round)


def build_round_plan(
    models: list[str],
    pure_target: int = 1500,
    mixed_target: int = 1500,
    pii_free_target: int = 1500,
    examples_per_round: int = 20,
) -> list[RoundSpec]:
    """Build the full list of rounds needed to hit the target example counts.

    Rounds are distributed round-robin across `models` and `DOCUMENT_TYPES`
    (and, for TIER3 rounds, the four pattern types) -- so, for example,
    three models each get roughly a third of the rounds, and no single
    pattern type or document type is over-represented just because of
    round ordering.

    Args:
        models: Eden AI "provider/model" strings to spread rounds across.
        pure_target: desired total TIER3-only examples (rounded up to a
            whole number of rounds -- the actual count may slightly exceed
            this target, never fall short of it).
        mixed_target: desired total TIER3-plus-other-entities examples,
            same rounding behavior.
        pii_free_target: desired total zero-entity examples, same rounding
            behavior. Reuses the same round/orchestrator machinery as the
            TIER3 targets -- only `composition` differs, and PII-free
            rounds don't get a pattern_type_focus (there's no TIER3 entity
            to emphasize a pattern for).
        examples_per_round: examples requested per API call.

    Returns:
        A list of RoundSpecs -- pure rounds first, then mixed, then
        PII-free.

    Raises:
        ValueError: if `models` is empty.
    """
    if not models:
        raise ValueError("build_round_plan requires at least one model")

    model_cycle = cycle(models)
    document_type_cycle = cycle(DOCUMENT_TYPES)
    pattern_type_cycle = cycle(sorted(KNOWN_PATTERN_TYPES))

    specs: list[RoundSpec] = []

    for _ in range(_rounds_needed(pure_target, examples_per_round)):
        specs.append(
            RoundSpec(
                round_id=str(uuid.uuid4()),
                model=next(model_cycle),
                composition="pure",
                document_type=next(document_type_cycle),
                example_count=examples_per_round,
                pattern_type_focus=next(pattern_type_cycle),
            )
        )

    for _ in range(_rounds_needed(mixed_target, examples_per_round)):
        specs.append(
            RoundSpec(
                round_id=str(uuid.uuid4()),
                model=next(model_cycle),
                composition="mixed",
                document_type=next(document_type_cycle),
                example_count=examples_per_round,
                pattern_type_focus=next(pattern_type_cycle),
            )
        )

    for _ in range(_rounds_needed(pii_free_target, examples_per_round)):
        specs.append(
            RoundSpec(
                round_id=str(uuid.uuid4()),
                model=next(model_cycle),
                composition="pii_free",
                document_type=next(document_type_cycle),
                example_count=examples_per_round,
                pattern_type_focus=None,
            )
        )

    return specs
