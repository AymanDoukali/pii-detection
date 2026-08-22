"""Async client for Eden AI's v3 chat completions endpoint.

Eden AI (https://www.edenai.co) is a unified API that proxies OpenAI,
Anthropic, Google, and other LLM providers behind one endpoint. Used here to
generate the TIER3/SIRET/IBAN/PII-free training batch across multiple model
families in one script, without writing a separate client per provider.

Design notes (see decisions.md for the full reasoning):
- Eden AI's v3 endpoint does NOT return per-call cost -- only token usage.
  Cost tracking was dropped from this pipeline's scope (see the session's
  decision) rather than computed client-side.
- Only 429 (rate limit) / 5xx (server error) / network timeouts are
  retried. A 422 (validation error -- e.g. a malformed request WE sent)
  is never retried, since retrying an invalid request just repeats the
  same failure.
"""

import asyncio
import json
import time
from dataclasses import dataclass

import httpx

EDEN_AI_CHAT_COMPLETIONS_URL = "https://api.edenai.run/v3/chat/completions"


class EdenAIError(Exception):
    """Base class for all Eden AI call failures."""


class EdenAIValidationError(EdenAIError):
    """The request itself was rejected (HTTP 422) -- not retryable.

    Retrying would resend the same invalid payload and fail identically;
    callers should log this and move on rather than retry.
    """


class EdenAITransientError(EdenAIError):
    """A retryable failure: rate limit (429), server error (5xx), timeout,
    or network failure. `call_eden_ai` already retries these internally --
    this is only raised after every retry attempt is exhausted.
    """


@dataclass
class EdenAICallResult:
    """Everything downstream code needs from one successful API call.

    `latency_seconds` times only the final, successful HTTP request --
    time spent on earlier failed attempts and backoff sleeps is not
    included, since it's not representative of "how fast is this model."
    """

    model: str
    content: str
    prompt_tokens: int
    completion_tokens: int
    latency_seconds: float
    attempts: int


async def call_eden_ai(
    client: httpx.AsyncClient,
    api_key: str,
    model: str,
    messages: list[dict],
    *,
    temperature: float = 1.0,
    max_tokens: int | None = None,
    response_format: dict | None = None,
    max_retries: int = 2,
    base_backoff_seconds: float = 1.0,
    timeout_seconds: float = 60.0,
) -> EdenAICallResult:
    """Call Eden AI's chat completions endpoint, with retry on transient failures.

    Args:
        client: a shared httpx.AsyncClient -- reused across calls (not
            created per-call) so TCP connections are pooled rather than
            re-established for every request, which matters when running
            many calls concurrently.
        api_key: Eden AI Bearer token.
        model: Eden AI's "provider/model-id" format, e.g. "openai/gpt-5.6".
        messages: standard OpenAI-style [{"role": ..., "content": ...}] list.
        temperature: sampling temperature, passed through to the provider.
        max_tokens: output token cap, passed through if set.
        response_format: Eden AI's structured-output / JSON-mode option, if
            the caller wants the provider to constrain its own output shape
            (reduces, but doesn't eliminate, malformed-JSON responses --
            callers should still validate what comes back).
        max_retries: total attempts (including the first), for 429/5xx/
            timeout/network failures only. Default 2 = the original attempt
            plus exactly one retry -- deliberately kept low so a batch of
            many calls fails fast on persistent problems (e.g. a bad model
            string, or a provider that's genuinely down) instead of each
            one burning multiple slow retry cycles. Persistent failures are
            meant to be handled by the diagnosis/fix flow (see the batch
            orchestrator), not by retrying harder in this function.
        base_backoff_seconds: delay before the 2nd attempt; doubles each
            retry after that (1s, 2s, 4s, ... for the default).
        timeout_seconds: per-request timeout passed to httpx.

    Returns:
        An EdenAICallResult with the response content and token usage.

    Raises:
        EdenAIValidationError: HTTP 422 -- the request was malformed.
            Never retried.
        EdenAITransientError: every retry attempt failed (429/5xx/timeout/
            network error).
        EdenAIError: any other unexpected HTTP status.
    """
    payload: dict = {"model": model, "messages": messages, "temperature": temperature}
    if max_tokens is not None:
        payload["max_tokens"] = max_tokens
    if response_format is not None:
        payload["response_format"] = response_format

    headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}

    last_error: EdenAITransientError | None = None
    for attempt in range(1, max_retries + 1):
        start = time.monotonic()
        try:
            response = await client.post(
                EDEN_AI_CHAT_COMPLETIONS_URL,
                json=payload,
                headers=headers,
                timeout=timeout_seconds,
            )
        except httpx.TimeoutException as exc:
            last_error = EdenAITransientError(f"timeout on attempt {attempt}/{max_retries}: {exc}")
        except httpx.NetworkError as exc:
            last_error = EdenAITransientError(f"network error on attempt {attempt}/{max_retries}: {exc}")
        else:
            latency_seconds = time.monotonic() - start

            if response.status_code == 200:
                # Decode the raw bytes as UTF-8 ourselves rather than
                # calling response.json() and trusting httpx's encoding
                # auto-detection. JSON is UTF-8 by definition (RFC 8259),
                # so there's nothing to "detect" -- but a real batch run
                # showed httpx guessing wrong on responses that were mostly
                # ASCII with sparse accented French characters, silently
                # corrupting them (e.g. "été" -> "�t�") rather than raising
                # an error. Decoding explicitly closes that off entirely.
                data = json.loads(response.content.decode("utf-8"))
                choice = data["choices"][0]
                usage = data["usage"]
                return EdenAICallResult(
                    model=model,
                    content=choice["message"]["content"],
                    prompt_tokens=usage["prompt_tokens"],
                    completion_tokens=usage["completion_tokens"],
                    latency_seconds=latency_seconds,
                    attempts=attempt,
                )

            if response.status_code == 422:
                # Not retryable -- raises immediately, skipping the backoff
                # loop entirely, since a malformed request will 422 every
                # time it's resent unchanged.
                raise EdenAIValidationError(f"HTTP 422 (validation): {response.text[:500]}")

            if response.status_code == 429 or response.status_code >= 500:
                last_error = EdenAITransientError(
                    f"HTTP {response.status_code} on attempt {attempt}/{max_retries}: {response.text[:500]}"
                )
            else:
                # An HTTP status we don't have specific handling for (e.g.
                # 401/403) -- also not retryable, since retrying an auth
                # failure with the same key will never succeed.
                raise EdenAIError(f"unexpected HTTP {response.status_code}: {response.text[:500]}")

        if attempt < max_retries:
            # Exponential backoff: base_backoff_seconds * 2^(attempt-1), so
            # attempt 1's failure waits base_backoff_seconds, attempt 2's
            # waits 2x that, and so on -- gives a struggling provider
            # increasing room to recover instead of hammering it at a fixed
            # interval.
            backoff_seconds = base_backoff_seconds * (2 ** (attempt - 1))
            await asyncio.sleep(backoff_seconds)

    assert last_error is not None  # loop always sets this before exhausting retries
    raise last_error
