"""Token bucket per host: yaml default rate, stricter robots ``Crawl-delay`` wins; fake clock."""

from __future__ import annotations

import threading
import time
from collections.abc import Callable


class HostRateLimiter:
    """``acquire(host)`` blocks until a token is available. Thread-safe.

    Capacity ``burst`` tokens, refilled at ``rps``; a host's ``Crawl-delay`` (seconds between
    requests) lowers its rate when stricter than ``rps``. Slots are reserved under the lock and
    slept outside it, so concurrent callers queue in order instead of stampeding.
    """

    def __init__(
        self,
        default_rps: float = 1.0,
        *,
        burst: int = 1,
        crawl_delays: dict[str, float] | None = None,
        overrides: dict[str, float] | None = None,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        if default_rps <= 0 or burst < 1:
            raise ValueError("default_rps must be > 0 and burst >= 1")
        self._rps, self._burst = default_rps, burst
        self._delays = dict(crawl_delays or {})
        self._over = dict(overrides or {})
        self._clock, self._sleep = clock, sleep
        self._lock = threading.Lock()
        self._state: dict[str, tuple[float, float]] = {}  # host -> (tokens, last)

    def rate_for(self, host: str) -> float:
        rps = self._over.get(host, self._rps)
        delay = self._delays.get(host)
        return min(rps, 1.0 / delay) if delay and delay > 0 else rps

    def acquire(self, host: str) -> float:
        """Wait for a token; return the seconds slept."""
        rate = self.rate_for(host)
        with self._lock:
            now = self._clock()
            tokens, last = self._state.get(host, (float(self._burst), now))
            tokens = min(float(self._burst), tokens + (now - last) * rate)
            tokens -= 1.0
            wait = -tokens / rate if tokens < 0 else 0.0
            self._state[host] = (tokens, now)
        if wait > 0:
            self._sleep(wait)
        return wait
