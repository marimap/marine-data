"""Tiny urlopen mock for adapter tests (no network): url -> (body, headers)."""

from __future__ import annotations

import io
import urllib.error
from pathlib import Path
from typing import Any

FIXTURES = Path(__file__).parent / "fixtures"


class FakeResp(io.BytesIO):
    def __init__(self, body: bytes, headers: dict[str, str]) -> None:
        super().__init__(body)
        self.headers = headers
        self.status = 200


def install(monkeypatch: Any, routes: dict[str, tuple[bytes, dict[str, str]] | bytes]) -> list[str]:
    calls: list[str] = []

    def fake_urlopen(req: Any, timeout: float = 0) -> FakeResp:
        url = req.full_url
        calls.append(url)
        if url not in routes:
            raise urllib.error.HTTPError(url, 404, "nf", {}, None)  # type: ignore[arg-type]
        hit = routes[url]
        body, headers = (hit, {}) if isinstance(hit, bytes) else hit
        return FakeResp(body, headers)

    monkeypatch.setattr("urllib.request.urlopen", fake_urlopen)
    return calls
