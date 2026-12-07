"""pool fetch against local http.server threads: cap, redirect policy, resume, row reasons."""

from __future__ import annotations

import io
import re
import tarfile
import threading
import zipfile
from collections.abc import Iterator
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pyarrow.parquet as pq
import pytest

from marinedata.adapters import _http
from marinedata.cli_pool import parse_bytes
from marinedata.harvest.policy import PolicyMissing
from marinedata.pool_fetch import FetchRow, fetch_source, merge_status


class Site:
    def __init__(self, files: dict[str, bytes], redirects: dict[str, str] | None = None) -> None:
        self.files, self.redirects, self.hits = files, redirects or {}, []
        site = self

        class H(BaseHTTPRequestHandler):
            def log_message(self, *a) -> None:
                pass

            def do_GET(self) -> None:
                site.hits.append((self.path, self.headers.get("Range", "")))
                if self.path in site.redirects:
                    self.send_response(302)
                    self.send_header("Location", site.redirects[self.path])
                    self.end_headers()
                    return
                data = site.files.get(self.path)
                if data is None:
                    self.send_error(404)
                    return
                m = re.fullmatch(r"bytes=(\d*)-(\d+)", self.headers.get("Range", ""))
                if m:
                    if m.group(1) == "":  # suffix range: the last N bytes
                        lo, hi = max(0, len(data) - int(m.group(2))), len(data) - 1
                    else:
                        lo, hi = int(m.group(1)), min(int(m.group(2)), len(data) - 1)
                    self.send_response(206)
                    self.send_header("Content-Range", f"bytes {lo}-{hi}/{len(data)}")
                    body = data[lo : hi + 1]
                else:
                    self.send_response(200)
                    body = data
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

        self.srv = ThreadingHTTPServer(("127.0.0.1", 0), H)
        threading.Thread(target=self.srv.serve_forever, daemon=True).start()

    @property
    def base(self) -> str:
        return f"http://127.0.0.1:{self.srv.server_port}"


@pytest.fixture
def make_site() -> Iterator:
    sites: list[Site] = []

    def make(files, redirects=None) -> Site:
        sites.append(Site(files, redirects))
        return sites[-1]

    yield make
    for s in sites:
        s.srv.shutdown()
    _http.set_harvest_hooks(None, None)


def rows_of(site: Site, names: list[str], kind="file", src="s1", member=None) -> list[FetchRow]:
    return [FetchRow(src, n, f"{site.base}/{n}", member or n, kind) for n in names]


def by_item(out: Path) -> dict[str, dict]:
    merge_status(out)
    return {r["item_id"]: r for r in pq.read_table(out / "fetch-status.parquet").to_pylist()}


def test_cap_stops_and_marks_rest(make_site, tmp_path):
    site = make_site({f"/f{i}.jpg": bytes([i]) * 100 for i in range(5)})
    s = fetch_source("s1", rows_of(site, [f"f{i}.jpg" for i in range(5)]), tmp_path, 250)
    st = by_item(tmp_path)
    assert (s["fetched"], s["cap_reached"], s["failed"]) == (2, 3, 0)
    assert s["wire_bytes"] == 200 <= 250
    assert [st[f"f{i}.jpg"]["status"] for i in range(5)] == ["fetched"] * 2 + ["cap_reached"] * 3
    assert all(st[f"f{i}.jpg"]["excluded_reason"] for i in range(2, 5))
    assert len(site.hits) == 3  # the third GET was sent; its body (100 B > 50 left) was refused


def test_resume_skips_fetched_and_continues_ledger(make_site, tmp_path):
    site = make_site({f"/f{i}.jpg": bytes([i]) * 100 for i in range(4)})
    rows = rows_of(site, [f"f{i}.jpg" for i in range(4)])
    fetch_source("s1", rows, tmp_path, 250)
    site.hits.clear()
    s = fetch_source("s1", rows, tmp_path, 1000)
    assert s["fetched"] == 4 and s["wire_bytes"] == 400 and s["wire_bytes_this_run"] == 200
    assert sorted(p for p, _ in site.hits) == ["/f2.jpg", "/f3.jpg"]
    assert len(list((tmp_path / "images").rglob("*.jpg"))) == 4


def test_failures_carry_a_reason_never_dropped(make_site, tmp_path):
    site = make_site({"/ok.jpg": b"x" * 10})
    s = fetch_source("s1", rows_of(site, ["ok.jpg", "gone.jpg"]), tmp_path, 1000)
    st = by_item(tmp_path)
    assert (s["fetched"], s["failed"]) == (1, 1)
    assert st["gone.jpg"]["status"] == "fetch_failed" and "404" in st["gone.jpg"]["excluded_reason"]
    assert len(st["ok.jpg"]["image_sha256"]) == 64


def test_redirect_target_is_policy_checked_before_connecting(make_site, tmp_path):
    other = make_site({"/img.jpg": b"y" * 10})
    # "localhost" is a second host name for the same machine: policy knows 127.0.0.1 only
    target = f"http://localhost:{other.srv.server_port}/img.jpg"
    site = make_site({}, {"/r.jpg": target})

    def guard(host: str) -> None:
        if host != "127.0.0.1":
            raise PolicyMissing(f"no harvest policy row for {host}")

    _http.set_harvest_hooks(guard, None)
    s = fetch_source("s1", rows_of(site, ["r.jpg"]), tmp_path, 1000)
    st = by_item(tmp_path)
    assert s["failed"] == 1 and "PolicyMissing" in st["r.jpg"]["excluded_reason"]
    assert other.hits == []  # never connected


def test_installer_refusal_blocks_every_row_before_any_request(make_site, tmp_path):
    site = make_site({"/a.jpg": b"a"})

    def installer(source: str) -> None:
        raise PolicyMissing(f"{source}: no harvest policy row for 127.0.0.1")

    s = fetch_source("s1", rows_of(site, ["a.jpg"]), tmp_path, 1000, installer=installer)
    assert s["failed"] == 1 and site.hits == []
    assert "harvest_blocked" in by_item(tmp_path)["a.jpg"]["excluded_reason"]


def test_zip_members_over_range_and_missing_member(make_site, tmp_path):
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_STORED) as zf:
        for i in range(4):
            zf.writestr(f"d/m{i}.jpg", bytes([i + 1]) * 200)
    site = make_site({"/z.zip": buf.getvalue()})
    rows = [
        FetchRow("s1", f"m{i}", f"{site.base}/z.zip", f"z.zip#d/m{i}.jpg", "zip_member")
        for i in (0, 1, 3)
    ]
    rows.append(FetchRow("s1", "nope", f"{site.base}/z.zip", "z.zip#d/nope.jpg", "zip_member"))
    s = fetch_source("s1", rows, tmp_path, 10_000)
    st = by_item(tmp_path)
    assert (s["fetched"], s["failed"], s["not_in_zip"]) == (3, 0, 1)
    assert (st["nope"]["status"], st["nope"]["excluded_reason"]) == ("not_in_zip", "not_in_zip")
    assert all(rng.startswith("bytes=") for _, rng in site.hits)


def test_zip_range_over_cap_is_refused_before_it_is_sent(make_site, tmp_path):
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_STORED) as zf:
        zf.writestr("big.jpg", b"z" * 5000)
    site = make_site({"/z.zip": buf.getvalue()})
    row = FetchRow("s1", "big", f"{site.base}/z.zip", "z.zip#big.jpg", "zip_member")
    s = fetch_source("s1", [row], tmp_path, 1500)
    assert s["cap_reached"] == 1 and s["wire_bytes"] <= 1500


def test_tar_shard_streams_once_and_flags_rows_not_in_shard(make_site, tmp_path):
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w") as tf:
        for n in ("a", "b", "c"):
            info = tarfile.TarInfo(f"images/{n}.jpg")
            info.size = 50
            tf.addfile(info, io.BytesIO(n.encode() * 50))
    site = make_site({"/shard.tar": buf.getvalue()})
    rows = [
        FetchRow("s1", n, f"{site.base}/shard.tar", f"images/{n}.jpg", "tar_member") for n in "abz"
    ]
    s = fetch_source("s1", rows, tmp_path, 1_000_000)
    st = by_item(tmp_path)
    assert (s["requested"], s["fetched"], s["not_in_shard"]) == (2, 2, 1)
    assert st["z"]["status"] == "not_in_shard" and st["z"]["excluded_reason"] == "not_in_shard"
    assert len(site.hits) == 1


def test_tar_stream_cut_at_cap(make_site, tmp_path):
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w") as tf:
        for n in ("a", "b"):
            info = tarfile.TarInfo(f"images/{n}.jpg")
            info.size = 5000
            tf.addfile(info, io.BytesIO(n.encode() * 5000))
    site = make_site({"/shard.tar": buf.getvalue()})
    rows = [
        FetchRow("s1", n, f"{site.base}/shard.tar", f"images/{n}.jpg", "tar_member") for n in "ab"
    ]
    s = fetch_source("s1", rows, tmp_path, 3000)  # Content-Length > cap: refused up front
    assert s["cap_reached"] == 2 and s["wire_bytes"] <= 3000


def test_parse_bytes():
    assert parse_bytes("15GB") == 15 * 10**9 and parse_bytes("2500MB") == 2500 * 10**6
    assert parse_bytes("1234") == 1234


def test_lzma_zip_member_is_fetched_with_its_neighbours(make_site, tmp_path):
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr("a.jpg", b"a" * 100, compress_type=zipfile.ZIP_STORED)
        zf.writestr("b.jpg", b"b" * 100, compress_type=zipfile.ZIP_LZMA)
    site = make_site({"/z.zip": buf.getvalue()})
    rows = [FetchRow("s1", n, f"{site.base}/z.zip", f"z.zip#{n}.jpg", "zip_member") for n in "ab"]
    s = fetch_source("s1", rows, tmp_path, 10_000)
    st = by_item(tmp_path)
    assert (s["fetched"], s["failed"]) == (2, 0)  # r22: method 14 (LZMA) is supported
    assert st["b"]["status"] == "fetched"
