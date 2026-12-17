"""Resilient Groq LLM client wrapper with validation retries, backoff, and caching."""

import json
import time
from typing import Any, Callable, Protocol, TypeVar, runtime_checkable

import groq
from pydantic import BaseModel, ValidationError

from rag.llm.cache import DiskCache
from rag.llm.throttle import TokenBucketThrottle
from rag.logging_utils import get_logger

T = TypeVar("T", bound=BaseModel)

_logger = get_logger(__name__)


class RawLLMResult(BaseModel):
    """Unparsed completion payload and token counts returned by an LLM transport."""

    content: str
    prompt_tokens: int = 0
    completion_tokens: int = 0
    finish_reason: str | None = None


class CallMetadata(BaseModel):
    """Execution telemetry returned alongside a validated structured LLM response."""

    model: str
    latency_ms: float
    prompt_tokens: int = 0
    completion_tokens: int = 0
    retries: int = 0
    cache_hit: bool = False


class TransientLLMError(Exception):
    """Retryable LLM transport failure such as HTTP 429 rate limits or 5xx/network errors."""

    def __init__(
        self,
        message: str,
        status_code: int | None = None,
        retry_after: float | None = None,
    ) -> None:
        """Store transient error details including optional status code and retry delay."""
        super().__init__(message)
        self.status_code = status_code
        self.retry_after = retry_after


class LLMOutputError(Exception):
    """Raised when LLM output is empty or fails Pydantic validation after all retries."""


@runtime_checkable
class LLMTransport(Protocol):
    """Protocol abstracting chat completion calls so tests can inject offline fakes."""

    def complete(
        self,
        model: str,
        messages: list[dict[str, str]],
        response_format: dict[str, Any] | None,
        temperature: float,
        max_completion_tokens: int,
    ) -> RawLLMResult:
        """Execute a single completion request and return raw text and token usage."""
        ...


def _parse_retry_after(response: Any) -> float | None:
    """Extract a non-negative Retry-After header delay in seconds if present."""
    headers = getattr(response, "headers", None)
    if headers is None:
        return None
    raw_value = headers.get("retry-after")
    if raw_value is None:
        return None
    try:
        delay = float(raw_value)
    except (TypeError, ValueError):
        return None
    return delay if delay >= 0.0 else None


class GroqTransport:
    """Production LLMTransport backed by the official groq.Groq client."""

    def __init__(self, api_key: str) -> None:
        """Initialize the Groq SDK client without logging or storing the raw API key."""
        self._client = groq.Groq(api_key=api_key)

    def complete(
        self,
        model: str,
        messages: list[dict[str, str]],
        response_format: dict[str, Any] | None,
        temperature: float,
        max_completion_tokens: int,
    ) -> RawLLMResult:
        """Call Groq chat completions and map transient or schema errors cleanly."""
        request_kwargs: dict[str, Any] = {
            "model": model,
            "messages": messages,
            "temperature": temperature,
            "max_completion_tokens": max_completion_tokens,
        }
        if response_format is not None:
            request_kwargs["response_format"] = response_format

        try:
            completion = self._client.chat.completions.create(**request_kwargs)
        except groq.RateLimitError as exc:
            raise TransientLLMError(
                f"Groq rate limit exceeded (HTTP {exc.status_code})",
                status_code=exc.status_code,
                retry_after=_parse_retry_after(exc.response),
            ) from exc
        except groq.InternalServerError as exc:
            raise TransientLLMError(
                f"Groq server error (HTTP {exc.status_code})",
                status_code=exc.status_code,
                retry_after=_parse_retry_after(exc.response),
            ) from exc
        except groq.APITimeoutError as exc:
            raise TransientLLMError("Groq API request timed out") from exc
        except groq.APIConnectionError as exc:
            raise TransientLLMError("Groq API connection failed") from exc
        except groq.BadRequestError as exc:
            raise LLMOutputError(
                f"Groq rejected completion request (HTTP {exc.status_code}): {exc.message}"
            ) from exc

        if not completion.choices:
            return RawLLMResult(content="")

        choice = completion.choices[0]
        usage = completion.usage
        return RawLLMResult(
            content=choice.message.content or "",
            prompt_tokens=int(getattr(usage, "prompt_tokens", 0) or 0),
            completion_tokens=int(getattr(usage, "completion_tokens", 0) or 0),
            finish_reason=choice.finish_reason,
        )


def build_json_schema_format(response_model: type[BaseModel]) -> dict[str, Any]:
    """Return Groq-compatible JSON object response_format metadata for response_model.

    Uses ``{"type": "json_object"}`` for broad model compatibility while ``call_llm``
    supplies the exact Pydantic JSON schema in the prompt and validates the response.
    """
    _ = response_model
    return {"type": "json_object"}


def _prepare_schema_messages(
    messages: list[dict[str, str]],
    schema_json: str,
) -> list[dict[str, str]]:
    """Return a copied message list with the expected JSON schema appended to instructions."""
    copied = [dict(message) for message in messages]
    instruction = (
        "Respond ONLY with a valid JSON object matching this JSON Schema:\n"
        f"{schema_json}"
    )
    for message in copied:
        if message.get("role") == "system":
            existing = message.get("content", "")
            message["content"] = f"{existing}\n\n{instruction}" if existing else instruction
            return copied
    copied.insert(0, {"role": "system", "content": instruction})
    return copied


def _estimate_tokens(messages: list[dict[str, str]], max_completion_tokens: int) -> int:
    """Estimate total request plus completion tokens for client-side throttling."""
    prompt_chars = sum(len(message.get("content", "")) for message in messages)
    return max(1, prompt_chars // 4 + max_completion_tokens)


def call_llm(
    transport: LLMTransport,
    model: str,
    messages: list[dict[str, str]],
    response_model: type[T],
    *,
    max_completion_tokens: int = 1024,
    temperature: float = 0.0,
    use_cache: bool = False,
    cache: DiskCache | None = None,
    throttle: TokenBucketThrottle | None = None,
    max_retries: int = 2,
    base_backoff_s: float = 1.0,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> tuple[T, CallMetadata]:
    """Invoke an LLM transport and return a validated Pydantic model with call telemetry.

    Handles optional opt-in disk caching, client-side rate limiting, exponential backoff
    on transient 429/5xx errors, and feedback retries on empty or invalid JSON outputs.
    """
    if max_retries < 0:
        raise ValueError(f"max_retries must be >= 0, got {max_retries}")

    schema = response_model.model_json_schema()
    schema_json = json.dumps(schema, ensure_ascii=False, sort_keys=True)

    cache_key = ""
    if use_cache and cache is not None:
        cache_key = cache.make_key(
            {
                "model": model,
                "messages": messages,
                "response_schema": schema,
                "temperature": temperature,
                "max_completion_tokens": max_completion_tokens,
            }
        )
        cached = cache.get(cache_key)
        if cached is not None:
            parsed = response_model.model_validate(cached["parsed"])
            metadata = CallMetadata(
                model=model,
                latency_ms=0.0,
                prompt_tokens=0,
                completion_tokens=0,
                retries=0,
                cache_hit=True,
            )
            return parsed, metadata

    working_messages = _prepare_schema_messages(messages, schema_json)
    response_format = build_json_schema_format(response_model)

    retries = 0
    total_prompt_tokens = 0
    total_completion_tokens = 0
    total_latency_ms = 0.0

    for attempt in range(max_retries + 1):
        if throttle is not None:
            throttle.acquire(
                estimated_tokens=_estimate_tokens(working_messages, max_completion_tokens)
            )

        t0 = time.perf_counter()
        try:
            raw = transport.complete(
                model=model,
                messages=working_messages,
                response_format=response_format,
                temperature=temperature,
                max_completion_tokens=max_completion_tokens,
            )
        except TransientLLMError as exc:
            total_latency_ms += (time.perf_counter() - t0) * 1000.0
            if attempt == max_retries:
                raise
            delay = exc.retry_after if exc.retry_after is not None else base_backoff_s * (2**attempt)
            sleep_fn(delay)
            retries += 1
            continue
        except LLMOutputError as exc:
            total_latency_ms += (time.perf_counter() - t0) * 1000.0
            if attempt == max_retries:
                raise
            working_messages.append(
                {
                    "role": "user",
                    "content": (
                        f"Your previous response failed JSON validation ({exc}). "
                        f"Respond ONLY with a valid JSON object matching:\n{schema_json}"
                    ),
                }
            )
            retries += 1
            continue

        total_latency_ms += (time.perf_counter() - t0) * 1000.0
        total_prompt_tokens += raw.prompt_tokens
        total_completion_tokens += raw.completion_tokens

        if raw.content.strip() == "":
            empty_msg = f"LLM returned empty content (finish_reason={raw.finish_reason!r})"
            if attempt == max_retries:
                raise LLMOutputError(empty_msg)
            working_messages.append(
                {
                    "role": "user",
                    "content": (
                        f"Your previous response was empty ({empty_msg}). "
                        "Respond concisely and ONLY with a valid JSON object matching the schema."
                    ),
                }
            )
            retries += 1
            continue

        try:
            parsed = response_model.model_validate_json(raw.content)
        except ValidationError as exc:
            if attempt == max_retries:
                raise LLMOutputError(
                    f"LLM output failed schema validation after {max_retries + 1} attempts: {exc}"
                ) from exc
            working_messages.append({"role": "assistant", "content": raw.content})
            working_messages.append(
                {
                    "role": "user",
                    "content": (
                        f"Your JSON output failed schema validation:\n{exc}\n\n"
                        "Fix the output and respond ONLY with a valid JSON object matching the schema."
                    ),
                }
            )
            retries += 1
            continue

        metadata = CallMetadata(
            model=model,
            latency_ms=round(total_latency_ms, 2),
            prompt_tokens=total_prompt_tokens,
            completion_tokens=total_completion_tokens,
            retries=retries,
            cache_hit=False,
        )

        if use_cache and cache is not None:
            cache.set(
                cache_key,
                {
                    "parsed": parsed.model_dump(mode="json"),
                    "prompt_tokens": total_prompt_tokens,
                    "completion_tokens": total_completion_tokens,
                },
            )

        _logger.info(
            "LLM call completed",
            extra={
                "fields": {
                    "model": metadata.model,
                    "latency_ms": metadata.latency_ms,
                    "prompt_tokens": metadata.prompt_tokens,
                    "completion_tokens": metadata.completion_tokens,
                    "retries": metadata.retries,
                    "cache_hit": metadata.cache_hit,
                }
            },
        )
        return parsed, metadata

    raise LLMOutputError("Exhausted all LLM retry attempts without a valid response")
