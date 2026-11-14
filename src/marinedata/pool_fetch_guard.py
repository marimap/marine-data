"""Per-host exclusivity and 503/429 backoff for ``pool fetch`` (r6).

* :class:`HostLocks` -- one ``flock`` file per download host under ``<out>/.locks``. A second
  process that would hit a locked host refuses to start (:class:`HostLocked`). The kernel drops
  the lock when the process dies, so a crashed run never leaves a stale lock behind.
* :func:`retry_after_of` / :func:`backoff_delay` / :func:`is_throttle` -- a row that fails with
  503/429 is retried (Retry-After, else exponential, capped at 5 min) up to ``MAX_ROW_RETRIES``
  times before the caller records ``fetch_failed``.
"""

from __future__ import annotations

import fcntl
import re
import urllib.error
import urllib.parse
from collections.abc import Iterable
from pathlib import Path
from typing import IO

MAX_ROW_RETRIES = 3
BACKOFF_BASE_S = 10.0
BACKOFF_CAP_S = 300.0
# 502/504: PANGAEA's overloaded front end answers Bad Gateway/Gateway Timeout (r21: 25 straight
# 502s aborted the per-image run as "failed units"); treated like a 503: back off, retry later.
_THROTTLE_CODES = (429, 502, 503, 504)
_CODE_IN_TEXT = re.compile(r"HTTP Error (429|502|503|504)\b")


class HostLocked(RuntimeError):
    """Another ``pool fetch`` process already holds this download host."""


def host_of(url: str) -> str:
    return (urllib.parse.urlsplit(url).hostname or "").lower()


class HostLocks:
    """Hold an exclusive non-blocking flock per host for the life of the context."""

    def __init__(self, out: Path, hosts: Iterable[str]) -> None:
        self.dir = out / ".locks"
        self.hosts = sorted({h for h in hosts if h})
        self._held: list[IO[str]] = []

    def __enter__(self) -> HostLocks:
        self.dir.mkdir(parents=True, exist_ok=True)
        try:
            for host in self.hosts:
                fh = (self.dir / f"{host}.lock").open("a+")
                try:
                    fcntl.flock(fh, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except OSError as exc:
                    fh.close()
                    raise HostLocked(
                        f"host {host} is locked by another pool fetch process "
                        f"({self.dir / (host + '.lock')}); one process per host (<= 1 req/s)"
                    ) from exc
                fh.seek(0)
                fh.truncate()
                fh.write(f"{host}\n")
                fh.flush()
                self._held.append(fh)
        except BaseException:
            self.release()
            raise
        return self

    def __exit__(self, *exc: object) -> None:
        self.release()

    def release(self) -> None:
        for fh in self._held:
            fcntl.flock(fh, fcntl.LOCK_UN)
            fh.close()
        self._held = []


def _http_error(exc: BaseException | None) -> urllib.error.HTTPError | None:
    seen = 0
    while exc is not None and seen < 8:
        if isinstance(exc, urllib.error.HTTPError):
            return exc
        exc = exc.__cause__ or exc.__context__
        seen += 1
    return None


def is_throttle(exc: BaseException) -> bool:
    """True when ``exc`` is (or was caused by) an HTTP 503/429."""
    err = _http_error(exc)
    if err is not None:
        return err.code in _THROTTLE_CODES
    return bool(_CODE_IN_TEXT.search(str(exc)))


def retry_after_of(exc: BaseException) -> float | None:
    err = _http_error(exc)
    raw = err.headers.get("Retry-After") if err is not None and err.headers else None
    if raw and raw.strip().isdigit():
        return float(raw.strip())
    return None


def backoff_delay(attempt: int, exc: BaseException) -> float:
    """Seconds before retry ``attempt`` (0-based): Retry-After if sent, else 10, 20, 40 ... s."""
    asked = retry_after_of(exc)
    wait = asked if asked is not None else BACKOFF_BASE_S * (2**attempt)
    return float(min(wait, BACKOFF_CAP_S))
