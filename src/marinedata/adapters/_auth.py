"""PANGAEA bearer token (r2a, D11): read from a file, sent ONLY to ``*.pangaea.de``.

The token path is ``$MARINEDATA_PANGAEA_TOKEN_FILE`` (default
``~/.config/marinedata/pangaea.token``).
The value lives in a closure: it is never logged, never put in an exception message and never
serialised into a manifest (the provider object has a redacted ``repr``).
"""

from __future__ import annotations

import os
from pathlib import Path

TOKEN_ENV = "MARINEDATA_PANGAEA_TOKEN_FILE"
DEFAULT_TOKEN_FILE = "~/.config/marinedata/pangaea.token"


class TokenMissing(RuntimeError):
    """The token file is absent or empty (message names the path, never the content)."""


def is_pangaea_host(host: str) -> bool:
    h = host.lower().rstrip(".")
    return h == "pangaea.de" or h.endswith(".pangaea.de")


def token_path() -> Path:
    return Path(os.environ.get(TOKEN_ENV) or DEFAULT_TOKEN_FILE).expanduser()


class PangaeaAuth:
    """Callable ``host -> headers``: a bearer header for PANGAEA hosts, ``{}`` elsewhere."""

    def __init__(self, path: Path | None = None) -> None:
        p = path or token_path()
        try:
            token = p.read_text().strip()
        except OSError as exc:
            raise TokenMissing(
                f"PANGAEA token file unreadable: {p} ({type(exc).__name__})"
            ) from exc
        if not token:
            raise TokenMissing(f"PANGAEA token file is empty: {p}")
        self._token = token

    def __call__(self, host: str) -> dict[str, str]:
        return {"Authorization": f"Bearer {self._token}"} if is_pangaea_host(host) else {}

    def __repr__(self) -> str:
        return "PangaeaAuth(<redacted>)"
