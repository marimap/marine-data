"""pool fetch r6: per-host lock and 503/429 backoff, with a mocked http module (no network)."""

from __future__ import annotations

import email.message
import io
import urllib.error
from pathlib import Path
from typing import Any

import pytest

from marinedata.pool_fetch import FetchRow, fetch_source
from marinedata.pool_fetch_guard import (
    BACKOFF_CAP_S,
    HostLocked,
    HostLocks,
    backoff_delay,
    is_throttle,
)

URL = "https://hs.pangaea.de/a.jpg"


def _err(code: int, retry_after: str | None = None) -> urllib.error.HTTPError:
    hdrs = email.message.Message()
    if retry_after is not None:
        hdrs["Retry-After"] = retry_after
    return urllib.error.HTTPError(URL, code, "x", hdrs, io.BytesIO(b""))


class FakeResp(io.BytesIO):
    def __init__(self, data: bytes) -> None:
        super().__init__(data)
        self.headers = {"Content-Length": str(len(data))}


class FakeHttp:
    """Fails with ``errors`` (in order) before serving; counts calls."""

    def __init__(self, errors: list[Exception]) -> None:
        self.errors, self.calls = list(errors), 0

    def open_url(self, url: str, **kw: Any) -> FakeResp:
        self.calls += 1
        if self.errors:
            raise self.errors.pop(0)
        return FakeResp(b"hello")


def _row() -> FetchRow:
    return FetchRow("pangaea-x", "1", URL, "a.jpg", "file")


def test_second_holder_of_a_host_is_refused(tmp_path: Path) -> None:
    with HostLocks(tmp_path, ["hs.pangaea.de"]):
        with (
            pytest.raises(HostLocked, match=r"hs\.pangaea\.de"),
            HostLocks(tmp_path, ["hs.pangaea.de", "other.org"]),
        ):
            pass
        with HostLocks(tmp_path, ["zenodo.org"]):  # another host is free
            pass
    with HostLocks(tmp_path, ["hs.pangaea.de"]):  # released on exit
        pass


def test_fetch_source_refuses_while_host_locked(tmp_path: Path) -> None:
    fake = FakeHttp([])
    with HostLocks(tmp_path, ["hs.pangaea.de"]), pytest.raises(HostLocked):
        fetch_source("pangaea-x", [_row()], tmp_path, 10**6, http_module=fake)
    assert fake.calls == 0 and not (tmp_path / "fetch-status-pangaea-x.jsonl").exists()


def test_503_honours_retry_after_then_succeeds(tmp_path: Path) -> None:
    fake, waits = FakeHttp([_err(503, "7"), _err(429)]), []
    s = fetch_source("pangaea-x", [_row()], tmp_path, 10**6, http_module=fake, sleep=waits.append)
    assert s["fetched"] == 1 and s["failed"] == 0
    assert waits == [7.0, 20.0]  # Retry-After first, then exponential (10 * 2**1)


def test_retries_capped_at_three_then_fetch_failed(tmp_path: Path) -> None:
    fake, waits = FakeHttp([_err(503)] * 10), []
    s = fetch_source("pangaea-x", [_row()], tmp_path, 10**6, http_module=fake, sleep=waits.append)
    assert fake.calls == 4 and len(waits) == 3  # 1 try + 3 retries
    assert s["failed"] == 1
    assert "503" in (tmp_path / "fetch-status-pangaea-x.jsonl").read_text()


def test_non_throttle_error_is_not_retried(tmp_path: Path) -> None:
    fake, waits = FakeHttp([_err(404)]), []
    s = fetch_source("pangaea-x", [_row()], tmp_path, 10**6, http_module=fake, sleep=waits.append)
    assert fake.calls == 1 and waits == [] and s["failed"] == 1


def test_backoff_is_capped_at_five_minutes_and_sees_wrapped_errors() -> None:
    assert backoff_delay(0, _err(503, "9999")) == BACKOFF_CAP_S == 300.0
    assert backoff_delay(9, _err(503)) == 300.0
    wrapped = RuntimeError("GET failed")
    wrapped.__cause__ = _err(503, "3")
    assert is_throttle(wrapped) and backoff_delay(0, wrapped) == 3.0
    assert not is_throttle(RuntimeError("boom"))
