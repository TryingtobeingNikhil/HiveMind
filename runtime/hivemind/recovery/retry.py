"""
Retry policy: exponential backoff with full jitter.

Jitter is not decoration. Without it, every client that failed at the same
moment retries at the same moment, and the provider that was overloaded gets
hit by a synchronised wave. "Full jitter" (sleep uniformly in [0, backoff])
spreads them out. See the AWS Architecture Blog, "Exponential Backoff And Jitter".
"""

from __future__ import annotations

import asyncio
import random
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from typing import TypeVar

T = TypeVar("T")


@dataclass
class RetryPolicy:
    max_attempts: int = 4
    base_delay: float = 0.5
    max_delay: float = 20.0
    jitter: bool = True
    rng: random.Random = field(default_factory=random.Random, repr=False)

    def delay(self, attempt: int, retry_after: float | None = None) -> float:
        """Delay before attempt ``attempt + 1``. Honours a server's Retry-After."""
        if retry_after is not None:
            return min(retry_after, self.max_delay)
        backoff = min(self.max_delay, self.base_delay * (2 ** (attempt - 1)))
        return self.rng.uniform(0, backoff) if self.jitter else backoff

    async def run(
        self,
        fn: Callable[[], Awaitable[T]],
        *,
        is_retryable: Callable[[Exception], bool],
        on_retry: Callable[[int, Exception, float], None] | None = None,
    ) -> T:
        attempt = 0
        while True:
            attempt += 1
            try:
                return await fn()
            except Exception as e:  # noqa: BLE001 - we classify below
                if attempt >= self.max_attempts or not is_retryable(e):
                    raise
                wait = self.delay(attempt, getattr(e, "retry_after", None))
                if on_retry:
                    on_retry(attempt, e, wait)
                await asyncio.sleep(wait)
