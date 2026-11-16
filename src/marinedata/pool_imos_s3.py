"""Rate-limited anonymous S3 client for the IMOS public bucket (r34): one process, one thread,
at most ``RATE_RPS`` requests per second over listings and GETs together.

Only ``imos-data.s3.ap-southeast-2.amazonaws.com`` is ever contacted. A transient error is retried
with backoff; ``MAX_THROTTLED`` consecutive 403/503 answers raise :class:`Throttled`
(no evasion)."""

from __future__ import annotations

import html
import re
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from .checksums import DOWNLOAD_USER_AGENT

HOST = "imos-data.s3.ap-southeast-2.amazonaws.com"
BASE = f"https://{HOST}"
RATE_RPS = 4.0
TIMEOUT_S = 60
RETRIES = 4
MAX_THROTTLED = 4
_KEY = re.compile(r"<Contents><Key>([^<]*)</Key>.*?<Size>(\d+)</Size>", re.S)
_PREFIX = re.compile(r"<CommonPrefixes><Prefix>([^<]*)</Prefix>")
_TOKEN = re.compile(r"<NextContinuationToken>([^<]*)</NextContinuationToken>")


class Throttled(RuntimeError):
    """Repeated 403/503 from the bucket: stop and report."""


@dataclass
class S3Client:
    min_interval: float = 1.0 / RATE_RPS
    clock: Callable[[], float] = time.monotonic
    sleep: Callable[[float], None] = time.sleep
    opener: Callable[..., Any] = urllib.request.urlopen
    requests: int = 0
    wire_bytes: int = 0
    _last: float = field(default=-1e9, repr=False)
    _throttled: int = field(default=0, repr=False)
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    def _pace(self) -> None:
        """Reserve the next request slot (thread-safe): slots are ``min_interval`` apart however
        many threads ask, so the total rate stays <= RATE_RPS while requests overlap in flight."""
        with self._lock:
            now = self.clock()
            slot = max(now, self._last + self.min_interval)
            self._last = slot
            self.requests += 1
        if slot > now:
            self.sleep(slot - now)

    def get(self, path_or_query: str, byte_range: tuple[int, int] | None = None) -> bytes:
        url = path_or_query if path_or_query.startswith("http") else f"{BASE}/{path_or_query}"
        if urllib.parse.urlsplit(url).hostname != HOST:
            raise ValueError(f"only {HOST} may be contacted: {url}")
        headers = {"User-Agent": DOWNLOAD_USER_AGENT}
        if byte_range:
            headers["Range"] = f"bytes={byte_range[0]}-{byte_range[1]}"
        last: Exception | None = None
        for attempt in range(RETRIES):
            self._pace()
            try:
                req = urllib.request.Request(url, headers=headers)
                with self.opener(req, timeout=TIMEOUT_S) as resp:
                    data: bytes = resp.read()
                with self._lock:
                    self._throttled = 0
                    self.wire_bytes += len(data)
                return data
            except urllib.error.HTTPError as exc:
                last = exc
                if exc.code in (403, 503):
                    with self._lock:
                        self._throttled += 1
                        n = self._throttled
                    if n >= MAX_THROTTLED:
                        raise Throttled(f"{n} consecutive {exc.code}: {url}") from exc
                elif exc.code == 404:
                    raise
            except (urllib.error.URLError, TimeoutError, OSError) as exc:
                last = exc
            self.sleep(min(2.0 * 2**attempt, 30.0))
        raise RuntimeError(f"giving up after {RETRIES} tries: {url}: {last}")

    def list_all(
        self, prefix: str, delimiter: str | None = None
    ) -> tuple[list[tuple[str, int]], list[str]]:
        """All ``(key, size)`` and common prefixes under ``prefix`` (1000 keys per request)."""
        keys: list[tuple[str, int]] = []
        prefixes: list[str] = []
        token = ""
        while True:
            q = {"list-type": "2", "prefix": prefix, "max-keys": "1000"}
            if delimiter:
                q["delimiter"] = delimiter
            if token:
                q["continuation-token"] = token
            body = self.get("?" + urllib.parse.urlencode(q)).decode("utf-8")
            keys += [(html.unescape(k), int(s)) for k, s in _KEY.findall(body)]
            prefixes += [html.unescape(x) for x in _PREFIX.findall(body)]
            nxt = _TOKEN.search(body)
            if not nxt:
                return keys, prefixes
            token = html.unescape(nxt.group(1))
