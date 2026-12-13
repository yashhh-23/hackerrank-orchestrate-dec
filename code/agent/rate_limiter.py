"""Per-provider token-bucket rate limiter and retry/backoff helper."""

from __future__ import annotations

import random
import threading
import time
from collections.abc import Callable
from typing import TypeVar

import httpx

T = TypeVar("T")


class TokenBucket:
    """Thread-safe token bucket throttler keyed by requests-per-minute."""

    def __init__(self, rpm: float) -> None:
        self.rpm = max(0.5, float(rpm))
        self.capacity = max(1.0, min(self.rpm, 5.0))
        self.tokens = self.capacity
        self.refill_rate = self.rpm / 60.0  # tokens per second
        self.last_refill = time.monotonic()
        self._lock = threading.Lock()

    def acquire(self) -> None:
        while True:
            with self._lock:
                now = time.monotonic()
                elapsed = now - self.last_refill
                self.tokens = min(self.capacity, self.tokens + elapsed * self.refill_rate)
                self.last_refill = now
                if self.tokens >= 1.0:
                    self.tokens -= 1.0
                    return
                wait_sec = (1.0 - self.tokens) / self.refill_rate
            time.sleep(max(0.05, wait_sec))


class RateLimiterRegistry:
    """Manages independent token buckets per provider/model tier."""

    def __init__(self, rpm_map: dict[str, float] | None = None) -> None:
        defaults = {
            "google_flash": 5.0,
            "google_lite": 15.0,
            "groq": 10.0,
            "openrouter": 20.0,
            "nim": 40.0,
        }
        if rpm_map:
            defaults.update(rpm_map)
        self._buckets = {k: TokenBucket(v) for k, v in defaults.items()}
        self._lock = threading.Lock()

    def bucket(self, key: str) -> TokenBucket:
        with self._lock:
            if key not in self._buckets:
                self._buckets[key] = TokenBucket(10.0)
            return self._buckets[key]

    def call_with_retry(
        self,
        bucket_key: str,
        fn: Callable[[], T],
        max_retries: int = 1,
    ) -> T:
        """Acquire a rate-limit token and retry transient 429/5xx errors with Retry-After + jitter."""
        last_exc: Exception | None = None
        for attempt in range(max_retries + 1):
            self.bucket(bucket_key).acquire()
            try:
                return fn()
            except (RetryableHTTPError, httpx.TimeoutException, httpx.ConnectError, httpx.RemoteProtocolError) as exc:
                last_exc = exc
                if attempt >= max_retries:
                    raise
                if isinstance(exc, RetryableHTTPError) and exc.retry_after is not None:
                    delay = max(0.0, float(exc.retry_after)) + random.uniform(0.1, 0.8)
                else:
                    delay = min(90.0, (2.0 ** attempt) * 2.0 + random.uniform(0.2, 1.5))
                time.sleep(delay)
        if last_exc is not None:
            raise last_exc
        raise RuntimeError("Retry loop exited unexpectedly")


class RetryableHTTPError(RuntimeError):
    """Raised on HTTP 429 / 5xx responses to trigger backoff and Retry-After handling."""

    def __init__(self, status_code: int, message: str, retry_after: float | None = None) -> None:
        super().__init__(f"HTTP {status_code}: {message}")
        self.status_code = status_code
        self.retry_after = retry_after
