"""Offline unit tests for TokenBucketThrottle, DiskCache, GroqTransport, and call_llm."""

from pathlib import Path
from typing import Any

import groq
import httpx
import pytest
from pydantic import BaseModel

from rag.llm.cache import DiskCache
from rag.llm.client import (
    CallMetadata,
    GroqTransport,
    LLMOutputError,
    LLMTransport,
    RawLLMResult,
    TransientLLMError,
    build_json_schema_format,
    call_llm,
)
from rag.llm.throttle import TokenBucketThrottle


class _SampleAnswer(BaseModel):
    """Minimal structured output schema for testing call_llm."""

    answer: str
    confidence: float


class _QueuedTransport:
    """Fake LLMTransport returning scripted RawLLMResult items or raising scripted errors."""

    def __init__(self, outcomes: list[RawLLMResult | Exception]) -> None:
        self._outcomes = list(outcomes)
        self.calls: list[dict[str, Any]] = []

    def complete(
        self,
        model: str,
        messages: list[dict[str, str]],
        response_format: dict[str, Any] | None,
        temperature: float,
        max_completion_tokens: int,
    ) -> RawLLMResult:
        """Record call inputs and return or raise the next scripted outcome."""
        self.calls.append(
            {
                "model": model,
                "messages": [dict(m) for m in messages],
                "response_format": response_format,
                "temperature": temperature,
                "max_completion_tokens": max_completion_tokens,
            }
        )
        outcome = self._outcomes.pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        return outcome


def test_call_llm_happy_path() -> None:
    """Verify valid first-attempt JSON returns parsed model, metadata, and zero retries."""
    transport = _QueuedTransport(
        [
            RawLLMResult(
                content='{"answer": "Use Qdrant locally.", "confidence": 0.95}',
                prompt_tokens=42,
                completion_tokens=18,
                finish_reason="stop",
            )
        ]
    )
    assert isinstance(transport, LLMTransport)

    original_messages = [{"role": "user", "content": "How is the vector store configured?"}]
    parsed, meta = call_llm(
        transport=transport,
        model="openai/gpt-oss-20b",
        messages=original_messages,
        response_model=_SampleAnswer,
        sleep_fn=lambda _s: None,
    )

    assert parsed == _SampleAnswer(answer="Use Qdrant locally.", confidence=0.95)
    assert isinstance(meta, CallMetadata)
    assert meta.retries == 0
    assert meta.cache_hit is False
    assert meta.prompt_tokens == 42
    assert meta.completion_tokens == 18
    assert meta.latency_ms >= 0.0
    assert transport.calls[0]["response_format"] == build_json_schema_format(_SampleAnswer)
    assert len(original_messages) == 1


def test_call_llm_validation_retry_appends_feedback_and_sums_tokens() -> None:
    """Verify malformed JSON or missing fields trigger validation feedback retry."""
    transport = _QueuedTransport(
        [
            RawLLMResult(
                content='{"answer": "Missing confidence field"}',
                prompt_tokens=30,
                completion_tokens=10,
                finish_reason="stop",
            ),
            RawLLMResult(
                content='{"answer": "Valid answer", "confidence": 0.8}',
                prompt_tokens=55,
                completion_tokens=15,
                finish_reason="stop",
            ),
        ]
    )

    parsed, meta = call_llm(
        transport=transport,
        model="openai/gpt-oss-20b",
        messages=[{"role": "system", "content": "Be concise."}, {"role": "user", "content": "Q?"}],
        response_model=_SampleAnswer,
        max_retries=2,
        sleep_fn=lambda _s: None,
    )

    assert parsed == _SampleAnswer(answer="Valid answer", confidence=0.8)
    assert meta.retries == 1
    assert meta.prompt_tokens == 85
    assert meta.completion_tokens == 25
    second_messages = transport.calls[1]["messages"]
    assert any("validation" in msg["content"].lower() for msg in second_messages)


def test_call_llm_empty_output_retries_and_raises_on_exhaustion() -> None:
    """Verify empty output retries cleanly and raises LLMOutputError once exhausted."""
    recovering_transport = _QueuedTransport(
        [
            RawLLMResult(content="   ", prompt_tokens=20, completion_tokens=50, finish_reason="length"),
            RawLLMResult(
                content='{"answer": "Recovered", "confidence": 0.7}',
                prompt_tokens=40,
                completion_tokens=12,
                finish_reason="stop",
            ),
        ]
    )

    parsed, meta = call_llm(
        transport=recovering_transport,
        model="openai/gpt-oss-20b",
        messages=[{"role": "user", "content": "Explain caching."}],
        response_model=_SampleAnswer,
        max_retries=1,
        sleep_fn=lambda _s: None,
    )
    assert parsed.answer == "Recovered"
    assert meta.retries == 1
    assert meta.prompt_tokens == 60
    assert meta.completion_tokens == 62

    always_empty_transport = _QueuedTransport(
        [
            RawLLMResult(content="", finish_reason="length"),
            RawLLMResult(content="  \n ", finish_reason="length"),
            RawLLMResult(content="", finish_reason="length"),
        ]
    )
    with pytest.raises(LLMOutputError, match="empty"):
        call_llm(
            transport=always_empty_transport,
            model="openai/gpt-oss-20b",
            messages=[{"role": "user", "content": "Explain caching."}],
            response_model=_SampleAnswer,
            max_retries=2,
            sleep_fn=lambda _s: None,
        )


def test_call_llm_transient_429_honors_retry_after_and_exponential_backoff() -> None:
    """Verify 429 retry_after overrides exponential backoff while fallback doubles per attempt."""
    sleeps_with_header: list[float] = []
    transport_header = _QueuedTransport(
        [
            TransientLLMError("rate limited", status_code=429, retry_after=2.5),
            RawLLMResult(
                content='{"answer": "OK", "confidence": 1.0}',
                prompt_tokens=10,
                completion_tokens=5,
            ),
        ]
    )

    parsed, meta = call_llm(
        transport=transport_header,
        model="openai/gpt-oss-20b",
        messages=[{"role": "user", "content": "Hello"}],
        response_model=_SampleAnswer,
        base_backoff_s=1.0,
        sleep_fn=sleeps_with_header.append,
    )
    assert parsed.answer == "OK"
    assert meta.retries == 1
    assert sleeps_with_header == [2.5]

    sleeps_exp: list[float] = []
    transport_exp = _QueuedTransport(
        [
            TransientLLMError("server busy", status_code=503, retry_after=None),
            TransientLLMError("timeout", status_code=None, retry_after=None),
            RawLLMResult(
                content='{"answer": "Done", "confidence": 0.9}',
                prompt_tokens=12,
                completion_tokens=6,
            ),
        ]
    )
    parsed_exp, meta_exp = call_llm(
        transport=transport_exp,
        model="openai/gpt-oss-20b",
        messages=[{"role": "user", "content": "Hello"}],
        response_model=_SampleAnswer,
        max_retries=2,
        base_backoff_s=1.0,
        sleep_fn=sleeps_exp.append,
    )
    assert parsed_exp.answer == "Done"
    assert meta_exp.retries == 2
    assert sleeps_exp == [1.0, 2.0]


def test_call_llm_disk_cache_respects_use_cache_flag(tmp_path: Path) -> None:
    """Verify use_cache=True reuses cached results and use_cache=False always hits transport."""
    cache = DiskCache(cache_dir=tmp_path / "cache")
    transport = _QueuedTransport(
        [
            RawLLMResult(
                content='{"answer": "First call", "confidence": 0.85}',
                prompt_tokens=20,
                completion_tokens=10,
            ),
            RawLLMResult(
                content='{"answer": "Uncached call", "confidence": 0.99}',
                prompt_tokens=22,
                completion_tokens=11,
            ),
        ]
    )
    messages = [{"role": "user", "content": "Cache test?"}]

    first, first_meta = call_llm(
        transport=transport,
        model="openai/gpt-oss-20b",
        messages=messages,
        response_model=_SampleAnswer,
        use_cache=True,
        cache=cache,
        sleep_fn=lambda _s: None,
    )
    assert first.answer == "First call"
    assert first_meta.cache_hit is False
    assert len(transport.calls) == 1

    second, second_meta = call_llm(
        transport=transport,
        model="openai/gpt-oss-20b",
        messages=messages,
        response_model=_SampleAnswer,
        use_cache=True,
        cache=cache,
        sleep_fn=lambda _s: None,
    )
    assert second == first
    assert second_meta.cache_hit is True
    assert second_meta.latency_ms == 0.0
    assert len(transport.calls) == 1

    third, third_meta = call_llm(
        transport=transport,
        model="openai/gpt-oss-20b",
        messages=messages,
        response_model=_SampleAnswer,
        use_cache=False,
        cache=cache,
        sleep_fn=lambda _s: None,
    )
    assert third.answer == "Uncached call"
    assert third_meta.cache_hit is False
    assert len(transport.calls) == 2


def test_token_bucket_throttle_rpm_and_tpm_with_fake_clock() -> None:
    """Verify depleting RPM or TPM triggers expected waits via sleep_fn."""
    now = [0.0]
    waits_rpm: list[float] = []

    def fake_clock() -> float:
        return now[0]

    def fake_sleep_rpm(seconds: float) -> None:
        waits_rpm.append(seconds)
        now[0] += seconds

    rpm_throttle = TokenBucketThrottle(
        rpm=2,
        tpm=10_000,
        clock_fn=fake_clock,
        sleep_fn=fake_sleep_rpm,
    )
    assert rpm_throttle.acquire(estimated_tokens=100) == 0.0
    assert rpm_throttle.acquire(estimated_tokens=100) == 0.0
    wait_rpm = rpm_throttle.acquire(estimated_tokens=100)
    assert wait_rpm == pytest.approx(30.0)
    assert waits_rpm == [pytest.approx(30.0)]

    now_tpm = [0.0]
    waits_tpm: list[float] = []

    def fake_sleep_tpm(seconds: float) -> None:
        waits_tpm.append(seconds)
        now_tpm[0] += seconds

    tpm_throttle = TokenBucketThrottle(
        rpm=60,
        tpm=1000,
        clock_fn=lambda: now_tpm[0],
        sleep_fn=fake_sleep_tpm,
    )
    assert tpm_throttle.acquire(estimated_tokens=600) == 0.0
    wait_tpm = tpm_throttle.acquire(estimated_tokens=600)
    assert wait_tpm == pytest.approx(12.0)
    assert waits_tpm == [pytest.approx(12.0)]


def test_groq_transport_maps_rate_limit_and_bad_request_without_network(monkeypatch) -> None:
    """Verify GroqTransport maps SDK 429 and 400 errors to TransientLLMError and LLMOutputError."""
    req = httpx.Request("POST", "https://api.groq.com/openai/v1/chat/completions")

    class _FakeCompletions:
        def __init__(self, exc: Exception) -> None:
            self._exc = exc

        def create(self, **_kwargs: Any) -> Any:
            raise self._exc

    class _FakeChat:
        def __init__(self, exc: Exception) -> None:
            self.completions = _FakeCompletions(exc)

    class _FakeGroqClient:
        def __init__(self, exc: Exception) -> None:
            self.chat = _FakeChat(exc)

    rate_resp = httpx.Response(429, headers={"retry-after": "3.5"}, request=req)
    rate_exc = groq.RateLimitError("Too many requests", response=rate_resp, body=None)
    monkeypatch.setattr(groq, "Groq", lambda api_key: _FakeGroqClient(rate_exc))

    transport_429 = GroqTransport(api_key="dummy-key-never-logged")
    with pytest.raises(TransientLLMError) as exc_info:
        transport_429.complete("openai/gpt-oss-20b", [{"role": "user", "content": "hi"}], None, 0.0, 64)
    assert exc_info.value.status_code == 429
    assert exc_info.value.retry_after == 3.5

    bad_resp = httpx.Response(400, request=req)
    bad_exc = groq.BadRequestError("json_validate_failed", response=bad_resp, body=None)
    monkeypatch.setattr(groq, "Groq", lambda api_key: _FakeGroqClient(bad_exc))

    transport_400 = GroqTransport(api_key="dummy-key-never-logged")
    with pytest.raises(LLMOutputError, match="400"):
        transport_400.complete("openai/gpt-oss-20b", [{"role": "user", "content": "hi"}], None, 0.0, 64)
