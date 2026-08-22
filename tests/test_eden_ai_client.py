"""Tests for src/pii_gateway/generators/eden_ai/client.py.

No real network calls -- every test uses httpx.MockTransport to substitute
a fake handler for the actual HTTP connection, so these run instantly and
never depend on Eden AI's real API being reachable or costing money.
"""

import json

import httpx
import pytest

from pii_gateway.generators.eden_ai.client import (
    EdenAIError,
    EdenAITransientError,
    EdenAIValidationError,
    call_eden_ai,
)

# Tiny backoff for every test -- we're testing the retry *logic*, not
# actually waiting out real delays. Real usage should use the default.
_FAST_BACKOFF = 0.001


def _success_response() -> httpx.Response:
    return httpx.Response(
        200,
        json={
            "choices": [{"message": {"content": '{"text": "hello"}'}}],
            "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
        },
    )


def _make_client(handler) -> httpx.AsyncClient:
    """Build an AsyncClient whose requests are served by `handler` instead
    of a real network connection.
    """
    return httpx.AsyncClient(transport=httpx.MockTransport(handler))


async def test_successful_call_returns_result():
    async def handler(request: httpx.Request) -> httpx.Response:
        return _success_response()

    async with _make_client(handler) as client:
        result = await call_eden_ai(client, "fake-key", "openai/gpt-5.6", [{"role": "user", "content": "hi"}])

    assert result.content == '{"text": "hello"}'
    assert result.prompt_tokens == 10
    assert result.completion_tokens == 5
    assert result.attempts == 1


async def test_accented_characters_decoded_correctly():
    """Regression test for a real batch run where httpx's encoding
    auto-detection corrupted accented French characters (e.g. "été"
    became "�t�") on responses with an ambiguous/missing charset. Builds
    the response from raw UTF-8-encoded bytes with a bare "application/json"
    content-type (no explicit charset) -- the exact shape that triggered
    the original bug -- to confirm our own explicit UTF-8 decode handles it
    regardless of what httpx's auto-detection would have guessed.
    """
    body = json.dumps(
        {
            "choices": [{"message": {"content": '{"text": "la sœur du patient est arrivée hier"}'}}],
            "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
        },
        ensure_ascii=False,
    ).encode("utf-8")

    async def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, content=body, headers={"content-type": "application/json"})

    async with _make_client(handler) as client:
        result = await call_eden_ai(client, "fake-key", "openai/gpt-5.6", [{"role": "user", "content": "hi"}])

    assert "sœur" in result.content
    assert "arrivée" in result.content
    assert "�" not in result.content  # no replacement characters


async def test_422_raises_validation_error_without_retry():
    call_count = 0

    async def handler(request: httpx.Request) -> httpx.Response:
        nonlocal call_count
        call_count += 1
        return httpx.Response(422, json={"detail": "bad request"})

    async with _make_client(handler) as client:
        with pytest.raises(EdenAIValidationError):
            await call_eden_ai(
                client, "fake-key", "openai/gpt-5.6", [{"role": "user", "content": "hi"}],
                base_backoff_seconds=_FAST_BACKOFF,
            )

    # Exactly one attempt -- a 422 must not be retried.
    assert call_count == 1


async def test_429_retries_then_succeeds():
    call_count = 0

    async def handler(request: httpx.Request) -> httpx.Response:
        nonlocal call_count
        call_count += 1
        if call_count < 3:
            return httpx.Response(429, text="rate limited")
        return _success_response()

    async with _make_client(handler) as client:
        result = await call_eden_ai(
            client, "fake-key", "openai/gpt-5.6", [{"role": "user", "content": "hi"}],
            max_retries=5, base_backoff_seconds=_FAST_BACKOFF,
        )

    assert call_count == 3
    assert result.attempts == 3
    assert result.content == '{"text": "hello"}'


async def test_exhausts_retries_raises_transient_error():
    call_count = 0

    async def handler(request: httpx.Request) -> httpx.Response:
        nonlocal call_count
        call_count += 1
        return httpx.Response(500, text="server error")

    async with _make_client(handler) as client:
        with pytest.raises(EdenAITransientError):
            await call_eden_ai(
                client, "fake-key", "openai/gpt-5.6", [{"role": "user", "content": "hi"}],
                max_retries=3, base_backoff_seconds=_FAST_BACKOFF,
            )

    assert call_count == 3


async def test_timeout_is_retried():
    call_count = 0

    async def handler(request: httpx.Request) -> httpx.Response:
        nonlocal call_count
        call_count += 1
        if call_count < 2:
            raise httpx.ConnectTimeout("simulated timeout")
        return _success_response()

    async with _make_client(handler) as client:
        result = await call_eden_ai(
            client, "fake-key", "openai/gpt-5.6", [{"role": "user", "content": "hi"}],
            max_retries=3, base_backoff_seconds=_FAST_BACKOFF,
        )

    assert call_count == 2
    assert result.attempts == 2


async def test_unexpected_status_raises_immediately_without_retry():
    call_count = 0

    async def handler(request: httpx.Request) -> httpx.Response:
        nonlocal call_count
        call_count += 1
        return httpx.Response(401, text="unauthorized")

    async with _make_client(handler) as client:
        with pytest.raises(EdenAIError):
            await call_eden_ai(
                client, "fake-key", "openai/gpt-5.6", [{"role": "user", "content": "hi"}],
                max_retries=3, base_backoff_seconds=_FAST_BACKOFF,
            )

    # A 401 will never succeed on retry (bad credentials, not a transient
    # condition) -- must raise on the first attempt, not burn all retries.
    assert call_count == 1


async def test_default_max_retries_is_one_retry_only():
    """Default policy: one retry, not several -- persistent failures should
    fail fast and be handled by the diagnosis/fix flow, not by retrying
    hard inside a single call.
    """
    call_count = 0

    async def handler(request: httpx.Request) -> httpx.Response:
        nonlocal call_count
        call_count += 1
        return httpx.Response(500, text="server error")

    async with _make_client(handler) as client:
        with pytest.raises(EdenAITransientError):
            # max_retries intentionally omitted -- testing the default.
            await call_eden_ai(
                client, "fake-key", "openai/gpt-5.6", [{"role": "user", "content": "hi"}],
                base_backoff_seconds=_FAST_BACKOFF,
            )

    # Default max_retries=2: the original attempt plus exactly one retry.
    assert call_count == 2


async def test_latency_only_measures_successful_attempt():
    """latency_seconds should reflect only the final successful request,
    not time spent on earlier failed attempts or backoff sleeps.
    """
    call_count = 0

    async def handler(request: httpx.Request) -> httpx.Response:
        nonlocal call_count
        call_count += 1
        if call_count < 2:
            return httpx.Response(429, text="rate limited")
        return _success_response()

    async with _make_client(handler) as client:
        result = await call_eden_ai(
            client, "fake-key", "openai/gpt-5.6", [{"role": "user", "content": "hi"}],
            max_retries=3, base_backoff_seconds=0.5,  # deliberately slow backoff
        )

    # If latency included the backoff sleep, this would be >= 0.5s.
    assert result.latency_seconds < 0.4
