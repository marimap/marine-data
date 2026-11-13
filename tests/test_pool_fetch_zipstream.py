"""``pool fetch`` kind zip_stream: PANGAEA allfiles.zip, no Content-Length, Range ignored."""

from __future__ import annotations

import contextlib
import hashlib
import io
import json
import struct
import threading
import zipfile
import zlib
from collections.abc import Iterator
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import pyarrow.parquet as pq
import pytest

from marinedata.adapters import _http
from marinedata.pool_fetch import FetchRow, fetch_source, merge_status
from marinedata.pool_fetch_zipstream import ZipStreamError, stream_members

TOKEN = "s3cr3t-token-value"


class _Unseekable(io.RawIOBase):
    """zipfile writes data descriptors (flag bit 3) when the target cannot seek."""

    def __init__(self) -> None:
        self.buf = bytearray()

    def writable(self) -> bool:
        return True

    def write(self, b) -> int:
        self.buf += bytes(b)
        return len(b)

    def tell(self) -> int:
        return len(self.buf)


def zip_bytes(
    members: dict[str, bytes], *, descriptor: bool, stored: tuple[str, ...] = ()
) -> bytes:
    sink = _Unseekable() if descriptor else io.BytesIO()
    with zipfile.ZipFile(sink, "w", zipfile.ZIP_DEFLATED) as zf:
        for name, data in members.items():
            kind = zipfile.ZIP_STORED if name in stored else zipfile.ZIP_DEFLATED
            zf.writestr(zipfile.ZipInfo(name), data, compress_type=kind)
    return bytes(sink.buf) if descriptor else sink.getvalue()  # type: ignore[union-attr]


def zip64_member(name: str, data: bytes) -> bytes:
    """Hand-built deflated member: 0xFFFFFFFF sizes + ZIP64 extra, 8-byte data descriptor."""
    c = zlib.compressobj(wbits=-15)
    comp = c.compress(data) + c.flush()
    nm = name.encode()
    extra = struct.pack("<HHQQ", 1, 16, 0, 0)  # real sizes follow in the descriptor
    head = struct.pack(
        "<4s5H3I2H", b"PK\x03\x04", 45, 0x8, 8, 0, 0, 0, 0xFFFFFFFF, 0xFFFFFFFF, len(nm), len(extra)
    )
    dd = struct.pack("<4sIQQ", b"PK\x07\x08", zlib.crc32(data), len(comp), len(data))
    return head + nm + extra + comp + dd


class Site:
    def __init__(self, files: dict[str, bytes]) -> None:
        self.files, self.hits, self.auth = files, [], []
        site = self

        class H(BaseHTTPRequestHandler):  # HTTP/1.0: no Content-Length, closes at the end
            def log_message(self, *a) -> None:
                pass

            def do_GET(self) -> None:
                site.hits.append(self.path)
                site.auth.append(self.headers.get("Authorization", ""))
                body = site.files.get(self.path)
                if body is None:
                    self.send_error(404)
                    return
                self.send_response(200)  # Range is ignored, no Content-Length
                self.end_headers()
                with contextlib.suppress(OSError):  # client closes early once it has its members
                    self.wfile.write(body)

        self.srv = HTTPServer(("127.0.0.1", 0), H)
        threading.Thread(target=self.srv.serve_forever, daemon=True).start()

    @property
    def base(self) -> str:
        return f"http://127.0.0.1:{self.srv.server_port}"


@pytest.fixture
def make_site() -> Iterator:
    sites: list[Site] = []

    def make(files) -> Site:
        sites.append(Site(files))
        return sites[-1]

    yield make
    for s in sites:
        s.srv.shutdown()
    _http.set_harvest_hooks(None, None)


IMG = {f"img{i}.jpg": bytes([i + 1]) * (3000 + i) for i in range(4)}
NOISE = {"data.tab": b"x" * 5000, "readme.txt": b"hello"}


def rows(site: Site, path: str, names: list[str], src: str = "pangaea-x") -> list[FetchRow]:
    return [FetchRow(src, f"{path}:{n}", f"{site.base}{path}", n, "zip_stream") for n in names]


def status(out: Path) -> dict[str, dict]:
    merge_status(out)
    return {r["item_id"]: r for r in pq.read_table(out / "fetch-status.parquet").to_pylist()}


@pytest.mark.parametrize("descriptor", [False, True])
def test_selected_members_only_stored_and_deflated(make_site, tmp_path, descriptor):
    members = {**NOISE, **IMG}
    z = zip_bytes(members, descriptor=descriptor, stored=("img1.jpg", "data.tab"))
    site = make_site({"/d/allfiles.zip": z})
    want = ["img0.jpg", "img1.jpg", "img3.jpg", "missing.jpg"]
    s = fetch_source(
        "pangaea-x", rows(site, "/d/allfiles.zip", want), tmp_path, 10**7, sleep=lambda _: None
    )
    st = status(tmp_path)
    assert (s["fetched"], s["not_in_zip"], s["failed"]) == (3, 1, 0)
    assert len(site.hits) == 1
    for n in ("img0.jpg", "img1.jpg", "img3.jpg"):
        r = st[f"/d/allfiles.zip:{n}"]
        assert r["status"] == "fetched" and r["image_sha256"] == hashlib.sha256(IMG[n]).hexdigest()
    miss = st["/d/allfiles.zip:missing.jpg"]
    assert miss["status"] == "not_in_zip" and miss["excluded_reason"] == "not_in_zip"
    stored = {p.name for p in (tmp_path / "images").rglob("*") if p.is_file()}
    assert len(stored) == 3  # noise members were never written


def test_zip64_header_and_8_byte_descriptor():
    data = b"zip64-payload" * 500
    z = (
        zip64_member("big.jpg", data)
        + zip64_member("skip.bin", b"q" * 100)
        + b"PK\x05\x06"
        + b"\0" * 18
    )
    got = list(stream_members(io.BytesIO(z), lambda n: n == "big.jpg"))
    assert [(m.name, m.data, m.error) for m in got] == [("big.jpg", data, None)]


def test_truncated_stream_raises():
    noise = hashlib.sha256(b"seed").digest() * 200
    z = zip_bytes({"a.jpg": noise}, descriptor=False, stored=("a.jpg",))
    with pytest.raises(ZipStreamError):
        list(stream_members(io.BytesIO(z[:2000]), lambda n: True))


def test_dataset_cap_aborts_stream_and_marks_rest(make_site, tmp_path):
    members = {f"i{i}.jpg": bytes([i]) * 4000 for i in range(5)}
    site = make_site(
        {"/d/allfiles.zip": zip_bytes(members, descriptor=True, stored=tuple(members))}
    )
    s = fetch_source(
        "pangaea-x",
        rows(site, "/d/allfiles.zip", list(members)),
        tmp_path,
        10**7,
        dataset_cap=9000,
        sleep=lambda _: None,
    )
    st = status(tmp_path)
    assert s["fetched"] == 2 and s["cap_reached"] == 3 and s["wire_bytes"] <= 9001
    assert all(
        r["excluded_reason"].startswith("dataset_cap")
        for r in st.values()
        if r["status"] == "cap_reached"
    )


def test_total_cap_stops_remaining_datasets(make_site, tmp_path):
    z = zip_bytes({"a.jpg": b"a" * 4000}, descriptor=True, stored=("a.jpg",))
    site = make_site({"/1/allfiles.zip": z, "/2/allfiles.zip": z})
    rs = rows(site, "/1/allfiles.zip", ["a.jpg"]) + rows(site, "/2/allfiles.zip", ["a.jpg"])
    s = fetch_source("pangaea-x", rs, tmp_path, 4500, sleep=lambda _: None)
    assert (s["fetched"], s["cap_reached"]) == (1, 1) and s["wire_bytes"] <= 4500


def test_resume_skips_finished_dataset_and_sleeps_between_archives(make_site, tmp_path):
    za = zip_bytes({"a.jpg": b"a" * 400}, descriptor=True)
    zb = zip_bytes({"b.jpg": b"b" * 400}, descriptor=True)
    site = make_site({"/1/allfiles.zip": za, "/2/allfiles.zip": zb})
    rs = rows(site, "/1/allfiles.zip", ["a.jpg"]) + rows(site, "/2/allfiles.zip", ["b.jpg"])
    naps: list[float] = []
    fetch_source("pangaea-x", rs, tmp_path, 10**7, sleep=naps.append)
    assert len(site.hits) == 2 and naps == [1.0]
    fetch_source("pangaea-x", rs, tmp_path, 10**7, sleep=naps.append)
    assert len(site.hits) == 2  # nothing re-requested


def test_no_token_in_status_or_logs(make_site, tmp_path, caplog):
    tok = tmp_path / "tok"
    tok.write_text(TOKEN)
    site = make_site({"/d/allfiles.zip": zip_bytes({"a.jpg": b"a" * 300}, descriptor=True)})
    _http.set_auth_provider(
        lambda host: {"Authorization": f"Bearer {TOKEN}"} if host == "127.0.0.1" else {}
    )
    try:
        out = tmp_path / "out"
        with caplog.at_level("DEBUG"):
            fetch_source(
                "pangaea-x",
                rows(site, "/d/allfiles.zip", ["a.jpg"]),
                out,
                10**7,
                sleep=lambda _: None,
            )
    finally:
        _http.set_auth_provider(None)
    assert site.auth == [f"Bearer {TOKEN}"]
    blob = TOKEN
    for p in out.rglob("*"):
        if p.is_file() and p.suffix in {".jsonl", ".json"}:
            assert blob not in p.read_text()
    assert blob not in caplog.text and blob not in json.dumps(status(out), default=str)
