"""Concurrent, rate-limited orchestration of TIER3/PII-free generation
rounds across multiple Eden AI models.

A "round" is one API call asking a model for a batch of examples with a
specific composition (pure TIER3 / mixed / PII-free). Rounds run
concurrently, bounded by a semaphore so the account-wide Eden AI rate limit
(10 req/s) isn't exceeded. Every round's outcome -- success or failure --
is recorded: successes are appended to the output file as they complete,
failures are appended to a separate diagnosis file (failures.jsonl) with
everything needed to regenerate them later via the fix script. No single
round's failure stops the batch; run_round() always returns an outcome
rather than raising.
"""

import asyncio
import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

import httpx

from pii_gateway.generators.eden_ai.client import EdenAIError, call_eden_ai
from pii_gateway.generators.eden_ai.schema import (
    GeneratedExample,
    GenerationValidationError,
    parse_generation_response,
)

# The shared prompt spec agreed on this session. Round-specific details
# (exact count, composition, document type, pattern-type emphasis) are
# appended as a separate user message per round by build_round_messages()
# rather than baked in here, so one system prompt serves every round.
GENERATION_SYSTEM_PROMPT = """You are generating synthetic French training data for a PII-detection model.

Four TIER3 pattern types, roughly evenly represented across the overall batch (a single round may emphasize one, per its instructions):
- kinship: identifying someone via a family relation to a named/identifiable person ("la sœur du patient", "le gendre de M. Roux")
- anaphora: a pronoun or possessive referring back to a previously named person in a way that itself carries identifying weight in context
- back_reference: referring to information stated earlier without repeating it ("l'adresse mentionnée plus haut", "le numéro de dossier cité précédemment")
- quasi_identifier_combo: a combination of details that aren't identifying alone but are together (e.g. "la seule sage-femme de la commune de moins de 30 ans")

Document types to rotate across: email professionnel, courrier administratif, note RH interne, compte-rendu médical-shaped (plausible medical-report style -- do not use real medical terminology in a way that implies genuine clinical content).

Diversity is critical -- avoid settling into a repeated sentence skeleton. Vary sentence length and structure, where in the sentence the PII-bearing phrase falls, formality register, which entities co-occur (don't always pair the same combination), and phrasing of the same underlying pattern_type. If you notice yourself repeating a structure, deliberately break from it.

For SIRET/IBAN when included: write a plausible-looking number of the correct length/shape (SIRET: 14 digits; IBAN: "FR" + 25 alphanumeric characters) -- it does NOT need to be checksum-valid, that gets corrected in post-processing. Just make it look realistic.

Output format: JSON Lines, one object per line, no other text before or after:
{"text": "...", "entities": [{"label": "TIER3", "value": "la sœur du patient", "pattern_type": "kinship"}, {"label": "SIRET", "value": "12345678900014"}], "document_type": "courrier_administratif", "composition": "mixed"}

entities[].value must be the EXACT literal substring as it appears in text (character-for-character, including accents/punctuation) -- this is how offsets get computed afterward, so precision here matters more than anything else in the format. pattern_type is required on TIER3 entities and must be omitted on every other entity.

The "composition" field must be exactly one of these three literal strings -- lowercase, underscore, no other spelling -- regardless of how this round's instructions describe it in prose: "pure", "mixed", "pii_free"."""


@dataclass(frozen=True)
class RoundSpec:
    """Everything needed to build one round's prompt -- and everything
    needed to regenerate it later, since this is exactly what gets
    serialized into failures.jsonl for the fix script to replay.
    """

    round_id: str
    model: str
    composition: str  # "pure" | "mixed" | "pii_free"
    document_type: str
    example_count: int = 20
    pattern_type_focus: str | None = None

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> "RoundSpec":
        return cls(**data)


@dataclass
class RoundOutcome:
    """Result of attempting one round. Always populated, success or
    failure, so the end-of-run summary reflects the whole batch, not just
    a bare count of "how many worked."

    A round with SOME malformed lines but at least one valid example still
    counts as success=True -- see parse_generation_response(). The
    malformed lines aren't silently lost, though: skipped_line_errors keeps
    what went wrong with each one, for visibility in the batch summary.
    """

    round_spec: RoundSpec
    success: bool
    latency_seconds: float = 0.0
    attempts: int = 0
    example_count: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    error_type: str | None = None
    error_message: str | None = None
    skipped_line_errors: list[str] = field(default_factory=list)


def build_round_messages(round_spec: RoundSpec) -> list[dict]:
    """Build the [system, user] message pair for one round.

    The system message is the fixed, shared instructions (GENERATION_SYSTEM_PROMPT);
    the user message carries this specific round's parameters.
    """
    instructions = [
        f"Generate exactly {round_spec.example_count} examples.",
        f"Document type for this round: {round_spec.document_type}.",
    ]

    if round_spec.composition == "pii_free":
        instructions.append(
            'Composition: PII-free (write exactly "composition": "pii_free" in the JSON -- '
            "lowercase, underscore, not the words \"PII-free\"). Every example must have ZERO "
            "entities -- no PII of any kind, of any tier. entities must be an empty list."
        )
    else:
        instructions.append("Every example must contain at least one TIER3 entity.")
        if round_spec.composition == "pure":
            instructions.append(
                'Composition: pure (write exactly "composition": "pure"). TIER3 only -- '
                "do not include any other entity labels."
            )
        else:
            instructions.append(
                'Composition: mixed (write exactly "composition": "mixed"). Mix in SIRET, IBAN, '
                "and/or incidental Tier 1 entities (names, dates, emails) alongside the TIER3 "
                "entity where natural."
            )
        if round_spec.pattern_type_focus:
            instructions.append(
                f"Emphasize the '{round_spec.pattern_type_focus}' TIER3 pattern type in "
                "most (not necessarily all) examples this round, for variety across rounds."
            )

    return [
        {"role": "system", "content": GENERATION_SYSTEM_PROMPT},
        {"role": "user", "content": "\n".join(instructions)},
    ]


async def run_round(
    client: httpx.AsyncClient,
    api_key: str,
    round_spec: RoundSpec,
    semaphore: asyncio.Semaphore,
) -> tuple[RoundOutcome, list[GeneratedExample]]:
    """Run one generation round end to end: call the model, validate its output.

    Never raises -- every failure mode (API error, malformed JSON, schema
    violation) is captured in the returned RoundOutcome instead, since this
    runs concurrently with many other rounds and one round's failure must
    not take down the rest of the batch.

    Args:
        client: shared httpx.AsyncClient (see eden_ai.client.call_eden_ai).
        api_key: Eden AI Bearer token.
        round_spec: what to generate and how.
        semaphore: bounds how many rounds call the API concurrently, to
            stay under Eden AI's account-wide rate limit. Held only for
            the API call itself, not for local JSON validation -- there's
            no reason to hold a network-call slot while doing CPU-bound
            parsing.

    Returns:
        A (RoundOutcome, examples) pair. `examples` is empty on failure.
    """
    messages = build_round_messages(round_spec)

    async with semaphore:
        try:
            call_result = await call_eden_ai(client, api_key, round_spec.model, messages)
        except EdenAIError as exc:
            return (
                RoundOutcome(
                    round_spec=round_spec,
                    success=False,
                    error_type=type(exc).__name__,
                    error_message=str(exc),
                ),
                [],
            )

    try:
        # parse_generation_response validates each line independently: a
        # response with some malformed lines still returns whatever good
        # examples the other lines produced. It only raises when NOT ONE
        # line in the whole response was usable.
        examples, skipped_line_errors = parse_generation_response(call_result.content)
    except GenerationValidationError as exc:
        return (
            RoundOutcome(
                round_spec=round_spec,
                success=False,
                latency_seconds=call_result.latency_seconds,
                attempts=call_result.attempts,
                prompt_tokens=call_result.prompt_tokens,
                completion_tokens=call_result.completion_tokens,
                error_type="GenerationValidationError",
                error_message=str(exc),
            ),
            [],
        )

    return (
        RoundOutcome(
            round_spec=round_spec,
            success=True,
            latency_seconds=call_result.latency_seconds,
            attempts=call_result.attempts,
            example_count=len(examples),
            prompt_tokens=call_result.prompt_tokens,
            completion_tokens=call_result.completion_tokens,
            skipped_line_errors=skipped_line_errors,
        ),
        examples,
    )


def _append_examples(path: Path, examples: list[GeneratedExample]) -> None:
    """Append examples to the output JSONL file, one per line."""
    with open(path, "a", encoding="utf-8") as f:
        for example in examples:
            f.write(example.model_dump_json() + "\n")


def _append_failure(path: Path, outcome: RoundOutcome) -> None:
    """Append one failed round's diagnosis record to failures.jsonl.

    The record is the round_spec (everything needed to regenerate it) plus
    the error details -- this file is both the human-readable diagnosis
    and the fix script's input queue.
    """
    record = {
        "round_spec": outcome.round_spec.to_dict(),
        "error_type": outcome.error_type,
        "error_message": outcome.error_message,
    }
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")


@dataclass
class BatchSummary:
    """The end-of-run statistics -- the "most interesting" numbers: how
    much of the batch actually worked, how long it took, and where the
    failures concentrated (by error type and by model).
    """

    total_rounds: int
    succeeded: int
    failed: int
    total_examples: int
    total_latency_seconds: float
    avg_latency_seconds: float
    min_latency_seconds: float
    max_latency_seconds: float
    total_prompt_tokens: int
    total_completion_tokens: int
    total_skipped_lines: int
    failures_by_type: dict[str, int]
    rounds_by_model: dict[str, int]

    def print_report(self) -> None:
        """Human-readable summary, printed at the end of a run."""
        print(f"\n{'=' * 60}")
        print("GENERATION BATCH SUMMARY")
        print(f"{'=' * 60}")
        print(f"Rounds:            {self.total_rounds} total, {self.succeeded} succeeded, {self.failed} failed")
        print(f"Examples generated: {self.total_examples}")
        if self.total_skipped_lines:
            print(
                f"Lines skipped within otherwise-successful rounds: {self.total_skipped_lines} "
                "(individual malformed examples discarded, not their whole round)"
            )
        if self.succeeded:
            print(
                f"Latency (successful rounds): avg {self.avg_latency_seconds:.2f}s, "
                f"min {self.min_latency_seconds:.2f}s, max {self.max_latency_seconds:.2f}s, "
                f"total {self.total_latency_seconds:.2f}s"
            )
        print(f"Tokens: {self.total_prompt_tokens} prompt, {self.total_completion_tokens} completion")
        print("Rounds per model:")
        for model, count in sorted(self.rounds_by_model.items()):
            print(f"  {model}: {count}")
        if self.failures_by_type:
            print("Failures by type:")
            for error_type, count in sorted(self.failures_by_type.items()):
                print(f"  {error_type}: {count}")
        print(f"{'=' * 60}\n")


def _summarize(outcomes: list[RoundOutcome]) -> BatchSummary:
    successes = [o for o in outcomes if o.success]
    failures = [o for o in outcomes if not o.success]
    latencies = [o.latency_seconds for o in successes]

    failures_by_type: dict[str, int] = {}
    for outcome in failures:
        key = outcome.error_type or "unknown"
        failures_by_type[key] = failures_by_type.get(key, 0) + 1

    rounds_by_model: dict[str, int] = {}
    for outcome in outcomes:
        model = outcome.round_spec.model
        rounds_by_model[model] = rounds_by_model.get(model, 0) + 1

    return BatchSummary(
        total_rounds=len(outcomes),
        succeeded=len(successes),
        failed=len(failures),
        total_examples=sum(o.example_count for o in successes),
        total_latency_seconds=sum(latencies),
        avg_latency_seconds=(sum(latencies) / len(latencies)) if latencies else 0.0,
        min_latency_seconds=min(latencies) if latencies else 0.0,
        max_latency_seconds=max(latencies) if latencies else 0.0,
        total_prompt_tokens=sum(o.prompt_tokens for o in outcomes),
        total_completion_tokens=sum(o.completion_tokens for o in outcomes),
        total_skipped_lines=sum(len(o.skipped_line_errors) for o in outcomes),
        failures_by_type=failures_by_type,
        rounds_by_model=rounds_by_model,
    )


async def run_batch(
    round_specs: list[RoundSpec],
    api_key: str,
    output_path: Path,
    failures_path: Path,
    max_concurrency: int = 5,
) -> BatchSummary:
    """Run every round in `round_specs` concurrently and report the results.

    Args:
        round_specs: the work to do.
        api_key: Eden AI Bearer token.
        output_path: JSONL file successful examples are appended to.
        failures_path: JSONL diagnosis file failed rounds are appended to
            (see _append_failure) -- this is the fix script's input.
        max_concurrency: how many rounds may call the API at once. A
            semaphore bounds concurrent *in-flight* requests, not requests
            issued per second directly -- but since each round's call
            realistically takes a few seconds, 5 concurrent requests keeps
            the actual request rate comfortably under Eden AI's 10 req/s
            account-wide cap without needing a full token-bucket rate
            limiter for what's currently a one-off batch script.

    Returns:
        A BatchSummary with the aggregate statistics.
    """
    semaphore = asyncio.Semaphore(max_concurrency)
    write_lock = asyncio.Lock()
    outcomes: list[RoundOutcome] = []

    async with httpx.AsyncClient() as client:
        tasks = [
            asyncio.create_task(run_round(client, api_key, spec, semaphore)) for spec in round_specs
        ]
        for task in asyncio.as_completed(tasks):
            outcome, examples = await task
            outcomes.append(outcome)
            # Write immediately as each round completes (not batched at the
            # end) so a crash partway through the run doesn't lose earlier
            # progress -- the lock just prevents two concurrent writers
            # from interleaving lines in the same file.
            async with write_lock:
                if outcome.success:
                    _append_examples(output_path, examples)
                else:
                    _append_failure(failures_path, outcome)

    return _summarize(outcomes)
