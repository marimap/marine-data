"""r18: zip_stream read timeout, retry-once of timed-out rows, early stop (mocked, no network)."""

from __future__ import annotations

import http.client
import io
import json
import zipfile
from email.message import Message

from marinedata.pool_fetch import (
    MAX_TIMEOUT_FAILURES,
    ZIP_READ_TIMEOUT_S,
    FetchRow,
    StatusLog,
    fetch_source,
)

SRC = "pangaea-roelfsema-pool"
URL = "https://download.pangaea.de/dataset/953063/allfiles.zip"
NAMES = [f"m{i}.bin" for i in range(6)]


def zip_bytes() -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_STORED) as z:
        for n in NAMES:
            z.writestr(n, n.encode() * 10)
    return buf.getvalue()


class Body(io.BytesIO):
    """Serves ``data``; raises TimeoutError once ``fail_after`` bytes were read."""

    def __init__(self, data: bytes, fail_after: int | None = None) -> None:
        super().__init__(data)
        self.headers = Message()
        self.fail_after = fail_after
        self.maxpos = 0

    def read(self, n: int = -1) -> bytes:
        if self.fail_after is not None and self.tell() >= self.fail_after:
            raise TimeoutError("The read operation timed out")
        if self.fail_after is not None and n is not None and n > 0:
            n = min(n, max(1, self.fail_after - self.tell()))
        out = super().read(n)
        self.maxpos = max(self.maxpos, self.tell())
        return out


class Http:
    def __init__(self, bodies: list[Body]) -> None:
        self.bodies, self.kws = bodies, []

    def open_url(self, url, headers=None, **kw):
        self.kws.append(kw)
        return self.bodies.pop(0)


def rows(names=NAMES):
    return [FetchRow(SRC, f"953063/{n}", URL, n, "zip_stream") for n in names]


def status(out):
    return StatusLog(out, SRC).rows


def test_stream_uses_300s_read_timeout(tmp_path):
    http = Http([Body(zip_bytes())])
    fetch_source(SRC, rows(), tmp_path, 10**9, http_module=http, sleep=lambda s: None)
    assert ZIP_READ_TIMEOUT_S == 300 and http.kws[0]["timeout"] == 300


def test_timed_out_rows_are_retried_once_and_written_members_are_skipped(tmp_path):
    z = zip_bytes()
    cut = z.index(b"m3.bin" * 10)  # stall in the middle of member 3
    http = Http([Body(z, fail_after=cut + 5), Body(z)])
    s1 = fetch_source(SRC, rows(), tmp_path, 10**9, http_module=http, sleep=lambda s: None)
    st = status(tmp_path)
    assert s1["fetched"] == 3 and s1["failed"] == 3
    assert all(st[f"953063/{n}\t{n}"]["timeout_failures"] == 1 for n in NAMES[3:])
    s2 = fetch_source(SRC, rows(), tmp_path, 10**9, http_module=http, sleep=lambda s: None)
    assert s2["fetched"] == 6 and s2["failed"] == 0  # retry fetched only the 3 missing
    assert len(http.kws) == 2


def test_second_timeout_leaves_the_row_failed_and_it_is_not_tried_a_third_time(tmp_path):
    z = zip_bytes()
    cut = z.index(b"m3.bin" * 10) + 5
    http = Http([Body(z, fail_after=cut), Body(z, fail_after=cut)])
    for _ in range(2):
        fetch_source(SRC, rows(), tmp_path, 10**9, http_module=http, sleep=lambda s: None)
    st = status(tmp_path)
    assert st["953063/m3.bin\tm3.bin"]["timeout_failures"] == MAX_TIMEOUT_FAILURES
    s3 = fetch_source(SRC, rows(), tmp_path, 10**9, http_module=http, sleep=lambda s: None)
    assert len(http.kws) == 2 and s3["failed"] == 3  # no third request


def test_pre_r18_timeout_record_counts_as_one_failure(tmp_path):
    rec = {
        "bytes": 0,
        "excluded_reason": "TimeoutError: The read operation timed out",
        "image_sha256": "",
        "item_id": "953063/m3.bin",
        "member": "m3.bin",
        "path": "",
        "source_id": SRC,
        "status": "fetch_failed",
        "url": URL,
    }
    (tmp_path / f"fetch-status-{SRC}.jsonl").write_text(json.dumps(rec) + "\n")
    z = zip_bytes()
    http = Http([Body(z)])
    s = fetch_source(SRC, rows(NAMES[3:4]), tmp_path, 10**9, http_module=http, sleep=lambda s: None)
    assert s["fetched"] == 1 and len(http.kws) == 1  # retried once


def test_early_stop_closes_the_connection_after_the_last_wanted_member(tmp_path):
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_STORED) as z:
        for n in NAMES:
            z.writestr(n, bytes([len(n)]) * (400 << 10))
    body = Body(buf.getvalue())
    http = Http([body])
    s = fetch_source(SRC, rows(NAMES[:2]), tmp_path, 10**9, http_module=http, sleep=lambda s: None)
    assert s["fetched"] == 2 and body.maxpos < len(buf.getvalue()) // 2  # the rest is never read


class DroppingBody(Body):
    def read(self, n: int = -1) -> bytes:
        if self.tell() >= self.fail_after:
            raise http.client.IncompleteRead(b"x", 100)
        return super().read(min(n, self.fail_after - self.tell()) if n and n > 0 else n)


def test_incomplete_read_excludes_unreached_rows_and_is_not_retried(tmp_path):
    z = zip_bytes()
    cut = z.index(b"m3.bin" * 10) + 5
    h = Http([DroppingBody(z, fail_after=cut), Body(z)])
    s = fetch_source(SRC, rows(), tmp_path, 10**9, http_module=h, sleep=lambda s: None)
    st = status(tmp_path)
    assert s["fetched"] == 3
    for n in NAMES[3:]:
        rec = st[f"953063/{n}\t{n}"]
        assert rec["status"] == "excluded"
        assert rec["excluded_reason"].startswith("stream_dropped: IncompleteRead")
    fetch_source(SRC, rows(), tmp_path, 10**9, http_module=h, sleep=lambda s: None)
    assert len(h.kws) == 1  # no second stream
