"""Wire-byte accounting for ``pool fetch`` (r5): a hard cap on body bytes received.

:class:`CountingHttp` is a drop-in for the ``http`` module argument of
:class:`~marinedata.adapters.remote_zip.RemoteZip`. Every request still goes through
``marinedata.adapters._http.open_url``, so the harvest guard, the rate limiter and the manual
redirect policy check (the Location host is checked before connecting) apply unchanged. Only
response bodies are counted (headers are not); a ranged request that cannot fit in the remaining
budget is refused before it is sent, and a streamed body is cut at the budget.
"""

from __future__ import annotations

import re
import time
from collections.abc import Callable
from types import ModuleType
from typing import Any

from .adapters import _http

_RANGE = re.compile(r"bytes=(\d+)-(\d+)")


class CapReached(RuntimeError):
    """The byte budget is spent: stop, and record the remaining rows as ``cap_reached``."""


class WireCounter:
    """Bytes received against a cap. ``cap_fn`` (r22): the cap is re-read at most every
    ``refresh_s`` (the trickle's cap is 420 GB minus what the build has spent since)."""

    def __init__(
        self,
        cap: int,
        used: int = 0,
        *,
        cap_fn: Callable[[], int] | None = None,
        refresh_s: float = 3600.0,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.cap = int(cap)
        self.used = int(used)
        self._cap_fn, self._refresh_s, self._clock = cap_fn, refresh_s, clock
        self._read_at = clock()

    def _refresh(self) -> None:
        if self._cap_fn is not None and self._clock() - self._read_at >= self._refresh_s:
            self._read_at = self._clock()
            self.cap = int(self._cap_fn())

    @property
    def remaining(self) -> int:
        self._refresh()
        return max(0, self.cap - self.used)


class CountingResponse:
    """Proxy for an open response; ``read`` never returns more than the budget allows."""

    def __init__(self, inner: Any, counter: WireCounter) -> None:
        self._inner = inner
        self._counter = counter

    def __getattr__(self, name: str) -> Any:
        return getattr(self._inner, name)

    def __enter__(self) -> CountingResponse:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def read(self, n: int = -1) -> bytes:
        room = self._counter.remaining
        want = room + 1 if n is None or n < 0 else min(n, room + 1)
        data = self._inner.read(want)
        if len(data) > room:  # one byte past the budget: the body does not fit
            self._counter.used += room
            raise CapReached(f"byte cap {self._counter.cap} reached mid-body")
        self._counter.used += len(data)
        return bytes(data)

    def close(self) -> None:
        self._inner.close()


class CountingHttp:
    """``open_url`` with a budget; exposes the harvest hooks the way ``_http`` does."""

    def __init__(self, counter: WireCounter, http: ModuleType | Any = _http) -> None:
        self.counter = counter
        self._http = http

    @property
    def _HARVEST_GUARD(self) -> Any:
        return getattr(self._http, "_HARVEST_GUARD", None)

    @property
    def _HARVEST_OBSERVER(self) -> Any:
        return getattr(self._http, "_HARVEST_OBSERVER", None)

    def open_url(self, url: str, *, headers: dict[str, str] | None = None, **kw: Any) -> Any:
        rng = (headers or {}).get("Range", "")
        m = _RANGE.fullmatch(rng)
        room = self.counter.remaining
        if room <= 0 or (m and int(m.group(2)) - int(m.group(1)) + 1 > room):
            raise CapReached(f"byte cap {self.counter.cap} reached before {url.split('?')[0]}")
        resp = self._http.open_url(url, headers=headers, **kw)
        length = resp.headers.get("Content-Length")
        if not m and length and length.isdigit() and int(length) > room:
            resp.close()
            raise CapReached(f"{url.split('?')[0]}: {length} bytes > {room} left under the cap")
        return CountingResponse(resp, self.counter)
