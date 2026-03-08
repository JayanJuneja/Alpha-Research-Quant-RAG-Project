"""
Token bucket rate limiter for external API calls.

Prevents hitting rate limits on OpenAI, Anthropic, and SEC EDGAR APIs.
Thread-safe implementation suitable for concurrent requests.
"""

import threading
import time
from dataclasses import dataclass

from config.logging_config import get_logger

logger = get_logger(__name__)


@dataclass
class RateLimitConfig:
    """Rate limit configuration."""

    requests_per_second: float
    burst_size: int = 10


class TokenBucketRateLimiter:
    """
    Token bucket rate limiter.

    Allows burst traffic up to bucket capacity while enforcing
    an average rate over time. Thread-safe.
    """

    def __init__(self, rate: float, burst: int = 10):
        self.rate = rate                    # Tokens added per second
        self.burst = burst                  # Max bucket capacity
        self._tokens = float(burst)         # Current token count
        self._last_refill = time.monotonic()
        self._lock = threading.Lock()

    def acquire(self, timeout: float = 30.0) -> bool:
        """
        Acquire a token, blocking until available or timeout.

        Returns True if token acquired, False if timed out.
        """
        deadline = time.monotonic() + timeout

        while True:
            with self._lock:
                self._refill()

                if self._tokens >= 1.0:
                    self._tokens -= 1.0
                    return True

            # Wait for next token
            wait_time = (1.0 - self._tokens) / self.rate
            if time.monotonic() + wait_time > deadline:
                logger.warning("Rate limiter timeout")
                return False

            time.sleep(min(wait_time, 0.1))

    def _refill(self) -> None:
        """Add tokens based on elapsed time."""
        now = time.monotonic()
        elapsed = now - self._last_refill
        self._tokens = min(self.burst, self._tokens + elapsed * self.rate)
        self._last_refill = now

    @property
    def available_tokens(self) -> float:
        """Current available tokens (approximate)."""
        with self._lock:
            self._refill()
            return self._tokens


# Pre-configured limiters for common APIs
openai_limiter = TokenBucketRateLimiter(rate=50, burst=60)
anthropic_limiter = TokenBucketRateLimiter(rate=40, burst=50)
sec_limiter = TokenBucketRateLimiter(rate=10, burst=10)


def get_limiter(provider: str) -> TokenBucketRateLimiter:
    """Get the rate limiter for a specific provider."""
    limiters = {
        "openai": openai_limiter,
        "anthropic": anthropic_limiter,
        "sec": sec_limiter,
    }
    return limiters.get(provider, TokenBucketRateLimiter(rate=10, burst=10))
