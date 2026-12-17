"""Client-side token-bucket rate limiter for LLM requests and token budgets."""

import time
from typing import Callable


class TokenBucketThrottle:
    """Dual token-bucket rate limiter tracking both requests/min and tokens/min.

    Using conservative defaults below Groq Free Plan limits (25 RPM and 7,000 TPM vs
    30 RPM and 8,000 TPM) prevents bursty traffic from hitting 429 rate limits while
    supporting injectable clocks and sleepers for zero-sleep unit tests.
    """

    def __init__(
        self,
        rpm: int = 25,
        tpm: int = 7000,
        clock_fn: Callable[[], float] = time.monotonic,
        sleep_fn: Callable[[float], None] = time.sleep,
    ) -> None:
        """Initialize full request and token buckets with configurable refill rates."""
        if rpm <= 0:
            raise ValueError(f"rpm must be > 0, got {rpm}")
        if tpm <= 0:
            raise ValueError(f"tpm must be > 0, got {tpm}")

        self.rpm = rpm
        self.tpm = tpm
        self._clock_fn = clock_fn
        self._sleep_fn = sleep_fn
        self._req_rate = rpm / 60.0
        self._tok_rate = tpm / 60.0
        self._requests = float(rpm)
        self._tokens = float(tpm)
        self._last_refill = clock_fn()

    def _refill(self, elapsed: float) -> None:
        """Refill both buckets based on elapsed seconds without exceeding capacity."""
        if elapsed <= 0.0:
            return
        self._requests = min(float(self.rpm), self._requests + elapsed * self._req_rate)
        self._tokens = min(float(self.tpm), self._tokens + elapsed * self._tok_rate)

    def acquire(self, estimated_tokens: int = 500) -> float:
        """Wait if needed until capacity allows one request, then deduct budgets.

        Returns the total seconds waited via ``sleep_fn``.
        """
        if estimated_tokens < 0:
            raise ValueError(f"estimated_tokens must be >= 0, got {estimated_tokens}")

        now = self._clock_fn()
        self._refill(max(0.0, now - self._last_refill))
        self._last_refill = now

        req_wait = max(0.0, (1.0 - self._requests) / self._req_rate)
        target_tokens = min(float(estimated_tokens), float(self.tpm))
        tok_wait = max(0.0, (target_tokens - self._tokens) / self._tok_rate)
        wait_s = max(req_wait, tok_wait)

        if wait_s > 0.0:
            self._sleep_fn(wait_s)
            after = self._clock_fn()
            # Handle both advancing clocks and static recording clocks in tests.
            slept_elapsed = max(wait_s, after - self._last_refill)
            self._refill(slept_elapsed)
            self._last_refill = max(self._last_refill, after)

        self._requests -= 1.0
        self._tokens -= float(estimated_tokens)

        if -1e-9 < self._requests < 0.0:
            self._requests = 0.0
        if estimated_tokens <= self.tpm and -1e-9 < self._tokens < 0.0:
            self._tokens = 0.0

        return wait_s
