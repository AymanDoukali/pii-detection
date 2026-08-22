"""Tests for src/pii_gateway/generators/eden_ai/orchestrator.py.

`call_eden_ai` is monkeypatched (not mocked at the HTTP layer, unlike
test_eden_ai_client.py) since these tests are about the orchestration
logic -- round dispatch, failure isolation, crash-safe writing, and
summary stats -- not about HTTP behavior, which is already covered.
"""

import asyncio
import json

import httpx

from pii_gateway.generators.eden_ai.client import EdenAICallResult, EdenAITransientError
from pii_gateway.generators.eden_ai.orchestrator import (
    RoundSpec,
    build_round_messages,
    run_batch,
    run_round,
)

VALID_JSONL = json.dumps(
    {
        "text": "la sœur du patient est arrivée",
        "entities": [{"label": "TIER3", "value": "la sœur du patient", "pattern_type": "kinship"}],
        "document_type": "courrier_administratif",
        "composition": "pure",
    }
)


def _round_spec(**overrides) -> RoundSpec:
    defaults = dict(
        round_id="r1",
        model="openai/gpt-5.6",
        composition="pure",
        document_type="courrier_administratif",
        example_count=1,
    )
    defaults.update(overrides)
    return RoundSpec(**defaults)


def test_round_spec_roundtrips_through_dict():
    spec = _round_spec(pattern_type_focus="kinship")
    restored = RoundSpec.from_dict(spec.to_dict())
    assert restored == spec


def test_build_round_messages_pii_free_says_zero_entities():
    spec = _round_spec(composition="pii_free")
    messages = build_round_messages(spec)
    user_content = messages[1]["content"]
    assert "ZERO entities" in user_content
    assert "TIER3" not in user_content  # pii_free rounds shouldn't mention TIER3 at all


def test_build_round_messages_pure_says_tier3_only():
    spec = _round_spec(composition="pure")
    user_content = build_round_messages(spec)[1]["content"]
    assert "TIER3 only" in user_content


def test_build_round_messages_mixed_mentions_siret_iban():
    spec = _round_spec(composition="mixed")
    user_content = build_round_messages(spec)[1]["content"]
    assert "SIRET" in user_content
    assert "IBAN" in user_content


async def test_run_round_success(monkeypatch):
    async def fake_call_eden_ai(client, api_key, model, messages, **kwargs):
        return EdenAICallResult(
            model=model, content=VALID_JSONL, prompt_tokens=100, completion_tokens=50,
            latency_seconds=1.5, attempts=1,
        )

    monkeypatch.setattr("pii_gateway.generators.eden_ai.orchestrator.call_eden_ai", fake_call_eden_ai)

    async with httpx.AsyncClient() as client:
        outcome, examples = await run_round(client, "key", _round_spec(), asyncio.Semaphore(1))

    assert outcome.success is True
    assert outcome.example_count == 1
    assert outcome.latency_seconds == 1.5
    assert len(examples) == 1


async def test_run_round_api_failure_captured_not_raised(monkeypatch):
    async def fake_call_eden_ai(client, api_key, model, messages, **kwargs):
        raise EdenAITransientError("simulated 500")

    monkeypatch.setattr("pii_gateway.generators.eden_ai.orchestrator.call_eden_ai", fake_call_eden_ai)

    async with httpx.AsyncClient() as client:
        outcome, examples = await run_round(client, "key", _round_spec(), asyncio.Semaphore(1))

    assert outcome.success is False
    assert outcome.error_type == "EdenAITransientError"
    assert examples == []


async def test_run_round_malformed_output_captured_not_raised(monkeypatch):
    async def fake_call_eden_ai(client, api_key, model, messages, **kwargs):
        return EdenAICallResult(
            model=model, content="not valid json at all", prompt_tokens=10, completion_tokens=5,
            latency_seconds=0.5, attempts=1,
        )

    monkeypatch.setattr("pii_gateway.generators.eden_ai.orchestrator.call_eden_ai", fake_call_eden_ai)

    async with httpx.AsyncClient() as client:
        outcome, examples = await run_round(client, "key", _round_spec(), asyncio.Semaphore(1))

    assert outcome.success is False
    assert outcome.error_type == "GenerationValidationError"
    assert examples == []


async def test_run_round_partial_success_keeps_good_lines(monkeypatch):
    """The behavior change this session was about: a response with one bad
    line among good ones must still succeed, keeping the good examples --
    not be discarded entirely the way a fully-invalid response is.
    """
    bad_line = "{not valid json"
    content = "\n".join([VALID_JSONL, bad_line])

    async def fake_call_eden_ai(client, api_key, model, messages, **kwargs):
        return EdenAICallResult(
            model=model, content=content, prompt_tokens=100, completion_tokens=50,
            latency_seconds=1.5, attempts=1,
        )

    monkeypatch.setattr("pii_gateway.generators.eden_ai.orchestrator.call_eden_ai", fake_call_eden_ai)

    async with httpx.AsyncClient() as client:
        outcome, examples = await run_round(client, "key", _round_spec(), asyncio.Semaphore(1))

    assert outcome.success is True
    assert outcome.example_count == 1
    assert len(examples) == 1
    assert len(outcome.skipped_line_errors) == 1


async def test_run_batch_writes_successes_and_failures(monkeypatch, tmp_path):
    async def fake_call_eden_ai(client, api_key, model, messages, **kwargs):
        if model == "good/model":
            return EdenAICallResult(
                model=model, content=VALID_JSONL, prompt_tokens=10, completion_tokens=5,
                latency_seconds=1.0, attempts=1,
            )
        raise EdenAITransientError("simulated failure")

    monkeypatch.setattr("pii_gateway.generators.eden_ai.orchestrator.call_eden_ai", fake_call_eden_ai)

    specs = [
        _round_spec(round_id="ok-1", model="good/model"),
        _round_spec(round_id="ok-2", model="good/model"),
        _round_spec(round_id="bad-1", model="broken/model"),
    ]
    output_path = tmp_path / "output.jsonl"
    failures_path = tmp_path / "failures.jsonl"

    summary = await run_batch(specs, "key", output_path, failures_path, max_concurrency=2)

    assert summary.total_rounds == 3
    assert summary.succeeded == 2
    assert summary.failed == 1
    assert summary.total_examples == 2
    assert summary.failures_by_type == {"EdenAITransientError": 1}
    assert summary.rounds_by_model == {"good/model": 2, "broken/model": 1}

    output_lines = output_path.read_text(encoding="utf-8").strip().splitlines()
    assert len(output_lines) == 2

    failure_lines = failures_path.read_text(encoding="utf-8").strip().splitlines()
    assert len(failure_lines) == 1
    failure_record = json.loads(failure_lines[0])
    assert failure_record["round_spec"]["round_id"] == "bad-1"
    assert failure_record["error_type"] == "EdenAITransientError"
