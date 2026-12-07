"""r22: network outages, transient retries, LZMA, trickle exclusion (mocked, no network)."""

from __future__ import annotations

import argparse
import io
import json
import socket
import subprocess
import urllib.error
import zipfile
from pathlib import Path

import pytest

from marinedata import cli_pool
from marinedata.adapters import _http
from marinedata.pool_fetch import FAILED, FetchRow, StatusLog, fetch_source, merge_status
from marinedata.pool_fetch_io import WireCounter
from marinedata.pool_fetch_net import (
    NetworkDownTimeout,
    is_network_down,
    wait_for_connectivity,
)
from marinedata.pool_fetch_perimage import fetch_perimage
from marinedata.pool_fetch_retry import is_transient
from marinedata.pool_perimage_trickle import build_remaining_cap
from marinedata.pool_trickle_exclude import SOURCE as PSRC
from marinedata.pool_trickle_exclude import exclude_for_trickle
from marinedata.pool_zero_guard import zero_fetch_verdict

ROOT = Path(__file__).resolve().parent.parent
SRC = "src1"


def dns_error(url="https://x.example/a"):
    return urllib.error.URLError(socket.gaierror(8, "nodename nor servname provided, or not known"))


class Resp(io.BytesIO):
    headers = {"Content-Length": "0"}  # noqa: RUF012


class Http:
    """``script`` entries are consumed one per request: bytes -> body, an exception -> raised."""

    def __init__(self, script, default=b"img"):
        self.script, self.default, self.calls = list(script), default, 0

    def open_url(self, url, headers=None, **kw):
        self.calls += 1
        item = self.script.pop(0) if self.script else self.default
        if isinstance(item, BaseException):
            raise item
        return Resp(item)


def file_rows(n, source=SRC):
    return [
        FetchRow(source, f"i{i}", f"https://host.example/{i}.jpg", f"{i}.jpg", "file")
        for i in range(n)
    ]


def no_sleep(_s):
    return None


# --- a. network down is not a failed unit ---------------------------------------------------


def test_network_down_classification():
    assert is_network_down(dns_error())
    assert is_network_down(urllib.error.URLError(ConnectionRefusedError(61, "refused")))
    assert is_network_down(urllib.error.URLError(OSError(51, "Network is unreachable")))
    assert is_network_down(urllib.error.URLError(ConnectionResetError(54, "reset")))  # on connect
    assert not is_network_down(ConnectionResetError(54, "reset"))  # mid-body: a dropped stream
    assert not is_network_down(urllib.error.HTTPError("u", 404, "nf", {}, None))
    assert not is_network_down(TimeoutError("read timed out"))
    wrapped = _http.RetriesExhausted("GET u failed")
    wrapped.__cause__ = dns_error()
    assert is_network_down(wrapped)


def test_wait_for_connectivity_probes_every_60s_and_gives_up_after_6h():
    answers = iter([False, False, True])
    sleeps = []
    waited = wait_for_connectivity(lambda: next(answers), sleeps.append)
    assert sleeps == [60.0, 60.0] and waited == 120.0
    with pytest.raises(NetworkDownTimeout):
        wait_for_connectivity(lambda: False, no_sleep)


def test_outage_longer_than_the_failure_cascade_does_not_abort_the_source(tmp_path):
    http = Http([dns_error() for _ in range(60)])  # 60 > MAX_CONSECUTIVE_FAILURES
    probes = iter([False] * 3 + [True] * 100)
    s = fetch_source(
        SRC, file_rows(5), tmp_path, 10**9, http_module=http, sleep=no_sleep,
        probe=lambda: next(probes),
    )  # fmt: skip
    assert (s["fetched"], s["failed"]) == (5, 0)


def test_network_never_back_leaves_rows_resumable_not_aborted(tmp_path):
    http = Http([dns_error() for _ in range(1000)])
    fetch_source(
        SRC, file_rows(3), tmp_path, 10**9, http_module=http, sleep=no_sleep, probe=lambda: False
    )
    log = StatusLog(tmp_path, SRC)
    recs = list(log.rows.values())
    assert {r["status"] for r in recs} == {FAILED}
    assert all(r["excluded_reason"].startswith("network_down") for r in recs)
    assert all(not log.done(r, tmp_path) for r in file_rows(3))  # a resume tries them again
    s = fetch_source(SRC, file_rows(3), tmp_path, 10**9, http_module=Http([]), sleep=no_sleep)
    assert s["fetched"] == 3


def test_perimage_waits_out_an_outage(tmp_path):
    rows = [
        FetchRow(PSRC, f"877551/i{i}.jpg", f"https://download.pangaea.de/x/{i}.jpg", "", "file")
        for i in range(3)
    ]
    http = Http([dns_error() for _ in range(40)])
    probes = iter([False, True])
    s = fetch_perimage(
        PSRC, rows, tmp_path, 10**9, http_module=http, sleep=no_sleep,
        probe=lambda: next(probes, True),
    )  # fmt: skip
    assert s["fetched"] == 3 and s["failed"] == 0


# --- b. a raising source step exits non-zero ------------------------------------------------


def test_run_fetch_exits_4_when_a_source_step_raises(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(cli_pool, "rows_from_table", lambda *_a: file_rows(1))
    monkeypatch.setattr(cli_pool, "make_installer", lambda *_a: None)

    def boom(*_a, **_k):
        raise RuntimeError("resolver blew up")

    monkeypatch.setattr(cli_pool, "fetch_source", boom)
    monkeypatch.setattr(cli_pool, "merge_status", lambda *_a: 0)
    args = argparse.Namespace(
        out=str(tmp_path), selection="s", source=None, specs="x", max_side=None, jpeg_quality=90,
        max_bytes=1, max_bytes_per_dataset=None, min_free_gb=0, stream_max_missing=None,
    )  # fmt: skip
    assert cli_pool.run_fetch(args) == 4
    assert "resolver blew up" in capsys.readouterr().err


# --- c. transient failures are retried, at most twice more ----------------------------------


def test_transient_reasons():
    for r in (
        "aborted after 25 consecutive failed units",
        "TimeoutError: The read operation timed out",
        "BrokenPipeError: [Errno 32] Broken pipe",
        "AccessRefused: https://s3.example/x",
        "RetriesExhausted: GET u failed: <urlopen error [Errno 8] nodename nor servname>",
        "unsupported_zip_member: method 14, flags 0x2",
    ):
        assert is_transient(r), r
    assert not is_transient("not_in_zip")
    assert not is_transient("decode_failed: OSError")


def test_transient_row_gets_two_more_attempts_then_stays_failed(tmp_path):
    row = file_rows(1)[0]
    for n in range(3):  # attempt + 2 resume retries
        log = StatusLog(tmp_path, SRC)
        assert not log.done(row, tmp_path)
        log.add(row, FAILED, reason="TimeoutError: The read operation timed out")
        assert StatusLog(tmp_path, SRC).rows[row.key]["retries"] == n
    assert StatusLog(tmp_path, SRC).done(row, tmp_path)


def test_an_aborted_cascade_does_not_use_up_a_retry(tmp_path):
    row = file_rows(1)[0]
    log = StatusLog(tmp_path, SRC)
    for _ in range(5):
        log.add(row, FAILED, reason="aborted after 25 consecutive failed units")
    assert not log.done(row, tmp_path) and log.rows[row.key]["retries"] == 0


def test_not_in_zip_stays_excluded(tmp_path):
    row = file_rows(1)[0]
    log = StatusLog(tmp_path, SRC)
    log.add(row, "not_in_zip", reason="not_in_zip")
    assert log.done(row, tmp_path)


def test_a_refused_presigned_url_is_re_resolved(tmp_path):
    http = Http([_http.AccessRefused("https://s3.example/x?sig=old", "HTTP 403")])
    s = fetch_source(SRC, file_rows(1), tmp_path, 10**9, http_module=http, sleep=no_sleep)
    assert s["fetched"] == 1 and http.calls == 2


# --- d. LZMA zip members ---------------------------------------------------------------------


def test_lzma_member_flag_bit_2_is_only_the_end_marker():
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr("a.bin", b"x" * 500, compress_type=zipfile.ZIP_LZMA)
    from marinedata.adapters.remote_zip import ZipMember, _lzma_inflate

    info = zipfile.ZipFile(io.BytesIO(buf.getvalue())).infolist()[0]
    assert info.flag_bits & 0x2  # EOS marker bit, not "encrypted"
    raw = buf.getvalue()[info.header_offset + 30 + len(b"a.bin") :][: info.compress_size]
    m = ZipMember(
        "a.bin", info.compress_size, 500, 14, info.header_offset, info.CRC, info.flag_bits
    )
    assert _lzma_inflate(m, raw) == b"x" * 500


# --- e. the build never races the trickle ----------------------------------------------------


def test_trickle_exclusion_is_counted_and_not_a_halt(tmp_path):
    rows = [
        FetchRow(PSRC, f"877551/i{i}.jpg", f"https://download.pangaea.de/{i}", "", "file")
        for i in range(4)
    ]
    # the build fetched i0 (per-image log); i1 failed; i2/i3 have no record at all
    fetch_perimage(PSRC, rows[:1], tmp_path, 10**9, http_module=Http([]), sleep=no_sleep)
    StatusLog(tmp_path, f"{PSRC}-perimage").add(rows[1], FAILED, reason="aborted after 25")
    counts = exclude_for_trickle(tmp_path, rows)
    assert counts == {"selected": 4, "fetched_by_build": 1, "pangaea_trickle": 3}
    assert exclude_for_trickle(tmp_path, rows) == counts  # idempotent
    merge_status(tmp_path)
    import pyarrow.parquet as pq

    recs = {r["item_id"]: r for r in pq.read_table(tmp_path / "fetch-status.parquet").to_pylist()}
    assert recs["877551/i0.jpg"]["status"] == "fetched"
    assert {recs[f"877551/i{i}.jpg"]["excluded_reason"] for i in (1, 2, 3)} == {"pangaea_trickle"}
    v = zero_fetch_verdict(list(recs.values()), {PSRC: 4})
    assert v["halt"] == {} and v["fetched"][PSRC] == 1


@pytest.mark.parametrize("script", ["pool_build_c.sh", "pangaea_trickle.sh"])
def test_scripts_parse(script):
    assert subprocess.run(["bash", "-n", str(ROOT / "scripts" / script)]).returncode == 0


def test_build_script_skips_pangaea_launch_when_trickle_lives():
    text = (ROOT / "scripts" / "pool_build_c.sh").read_text()
    assert "trickle_live" in text and "TRICKLE_LIVE=1" in text and "pool_trickle_exclude" in text


# --- f. the trickle's cap follows the build's spending ----------------------------------------


def test_wire_counter_rereads_the_cap_hourly():
    now = [0.0]
    caps = iter([60])
    c = WireCounter(100, 10, cap_fn=lambda: next(caps), clock=lambda: now[0])
    assert c.remaining == 90
    now[0] = 3599
    assert c.remaining == 90
    now[0] = 3601
    assert c.remaining == 50  # the cap fell to 60: 60 - 10 used


def test_build_remaining_cap_sums_every_build_ledger(tmp_path):
    (tmp_path / "fetch-ledger-a.json").write_text(json.dumps({"wire_bytes": 30}))
    (tmp_path / "fetch-ledger-b.json").write_text(json.dumps({"wire_bytes": 20}))
    assert build_remaining_cap(tmp_path, 100) == 50
    assert build_remaining_cap(tmp_path, 40) == 0
