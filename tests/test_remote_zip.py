"""RemoteZip against local http.server threads: no internet."""

from __future__ import annotations

import io
import re
import struct
import threading
import zipfile
import zlib
from collections.abc import Iterator
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

from marinedata.adapters import _http
from marinedata.adapters.remote_zip import (
    CrcMismatch,
    NotRandomAccess,
    RangeNotSupported,
    RemoteZip,
    UnsupportedMember,
    ZipFormatError,
    open_remote_archive,
    parse_central_directory,
)


def zinfo(name: str, method: int) -> zipfile.ZipInfo:
    zi = zipfile.ZipInfo(name)
    zi.compress_type = method
    return zi


def _make_zip(
    members: dict[str, bytes], *, method: int = zipfile.ZIP_DEFLATED, zip64=False
) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", method) as zf:
        for name, data in members.items():
            with zf.open(zinfo(name, method), "w", force_zip64=zip64) as fh:
                fh.write(data)
    return buf.getvalue()


class _Site:
    """Serve ``files`` with Range support; ``ignore_range`` answers 200; ``redirect`` 302s."""

    def __init__(self, files: dict[str, bytes], *, ignore_range=False, redirect_to=None) -> None:
        self.files, self.ignore_range, self.redirect_to = files, ignore_range, redirect_to
        self.log: list[str] = []
        site = self

        class H(BaseHTTPRequestHandler):
            def log_message(self, *a) -> None:
                pass

            def do_GET(self) -> None:
                site.log.append(self.headers.get("Range", ""))
                if site.redirect_to:
                    self.send_response(302)
                    self.send_header("Location", site.redirect_to + self.path)
                    self.end_headers()
                    return
                data = site.files[self.path]
                rng = self.headers.get("Range")
                m = re.fullmatch(r"bytes=(\d*)-(\d*)", rng or "")
                if site.ignore_range or not m:
                    self.send_response(200)
                    self.send_header("Content-Length", str(len(data)))
                    self.end_headers()
                    self.wfile.write(data)
                    return
                a, b = m.groups()
                if a == "":
                    lo, hi = max(0, len(data) - int(b)), len(data) - 1
                else:
                    lo, hi = int(a), min(int(b or len(data) - 1), len(data) - 1)
                self.send_response(206)
                self.send_header("Content-Range", f"bytes {lo}-{hi}/{len(data)}")
                self.send_header("Content-Length", str(hi - lo + 1))
                self.end_headers()
                self.wfile.write(data[lo : hi + 1])

        self.srv = ThreadingHTTPServer(("127.0.0.1", 0), H)
        self.port = self.srv.server_address[1]
        threading.Thread(target=self.srv.serve_forever, daemon=True).start()

    def close(self) -> None:
        self.srv.shutdown()
        self.srv.server_close()


@pytest.fixture
def serve() -> Iterator:
    sites: list[_Site] = []

    def make(files, **kw) -> _Site:
        s = _Site(files, **kw)
        sites.append(s)
        return s

    yield make
    for s in sites:
        s.close()
    _http.set_harvest_hooks(None, None, None)


PAYLOAD = {
    "a/one.jpg": b"\xff\xd8" + bytes(range(256)) * 40,
    "a/two.jpg": b"two" * 5000,
    "b/three.txt": b"hello world " * 100,
    "empty.bin": b"",
}


@pytest.mark.parametrize("method", [zipfile.ZIP_DEFLATED, zipfile.ZIP_STORED])
def test_list_and_read(serve, method) -> None:
    blob = _make_zip(PAYLOAD, method=method)
    site = serve({"/x.zip": blob})
    rz = RemoteZip(f"http://127.0.0.1:{site.port}/x.zip")
    ms = {m.name: m for m in rz.members()}
    assert set(ms) == set(PAYLOAD)
    assert ms["a/two.jpg"].size == 15000 and ms["a/two.jpg"].method == method
    for name, data in PAYLOAD.items():
        assert rz.read_member(name) == data
    assert all(r.startswith("bytes=") for r in site.log)  # never a bare GET
    with pytest.raises(KeyError):
        rz.read_member("nope")


def test_only_selected_bytes_transferred(serve) -> None:
    big = {f"f{i:03d}.bin": bytes([i]) * 200000 for i in range(50)}
    blob = _make_zip(big, method=zipfile.ZIP_STORED)
    site = serve({"/x.zip": blob})
    rz = RemoteZip(f"http://127.0.0.1:{site.port}/x.zip", gap_bytes=0)
    assert rz.read_member("f025.bin") == big["f025.bin"]
    assert rz.bytes_transferred < len(blob) // 10


def test_adjacent_members_merge_and_gaps_split(serve) -> None:
    files = {f"f{i:02d}.bin": bytes([i]) * 1000 for i in range(10)}
    site = serve({"/x.zip": _make_zip(files, method=zipfile.ZIP_STORED)})
    url = f"http://127.0.0.1:{site.port}/x.zip"
    rz = RemoteZip(url, gap_bytes=2500)
    rz.members()
    n = rz.requests
    got = dict(rz.read_members(["f01.bin", "f02.bin", "f04.bin"]))
    assert got == {k: files[k] for k in ("f01.bin", "f02.bin", "f04.bin")}
    assert rz.requests - n == 1  # gap of one 1 kB member <= 2500
    rz2 = RemoteZip(url, gap_bytes=0)
    rz2.members()
    n = rz2.requests
    dict(rz2.read_members(["f01.bin", "f04.bin", "f08.bin"]))
    assert rz2.requests - n == 3


def test_crc_mismatch_raises(serve) -> None:
    blob = bytearray(_make_zip({"a.bin": b"abcdefgh" * 100}, method=zipfile.ZIP_STORED))
    at = blob.find(b"abcdefgh")
    blob[at] ^= 0xFF  # corrupt data, keep CRC
    site = serve({"/x.zip": bytes(blob)})
    with pytest.raises(CrcMismatch):
        RemoteZip(f"http://127.0.0.1:{site.port}/x.zip").read_member("a.bin")


def test_unsupported_method_and_encryption(serve) -> None:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_BZIP2) as zf:
        zf.writestr("b.bin", b"x" * 100)
    site = serve({"/x.zip": buf.getvalue()})
    with pytest.raises(UnsupportedMember, match="method 12"):
        RemoteZip(f"http://127.0.0.1:{site.port}/x.zip").read_member("b.bin")
    blob = bytearray(_make_zip({"c.bin": b"x" * 10}))
    cd = blob.find(b"PK\x01\x02")
    flags_at = cd + 8
    blob[flags_at] |= 1
    site2 = serve({"/y.zip": bytes(blob)})
    with pytest.raises(UnsupportedMember, match="encrypted"):
        RemoteZip(f"http://127.0.0.1:{site2.port}/y.zip").read_member("c.bin")


def test_range_ignored_is_refused(serve) -> None:
    site = serve({"/x.zip": _make_zip(PAYLOAD)}, ignore_range=True)
    with pytest.raises(RangeNotSupported, match="Range ignored"):
        RemoteZip(f"http://127.0.0.1:{site.port}/x.zip").members()


def test_not_a_zip_raises(serve) -> None:
    site = serve({"/x.zip": b"not a zip at all" * 100})
    with pytest.raises(ZipFormatError):
        RemoteZip(f"http://127.0.0.1:{site.port}/x.zip").members()


def test_zip64_many_entries(serve) -> None:
    n = 65_600  # > 65,535: zipfile writes the ZIP64 EOCD record + locator
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_STORED) as zf:
        for i in range(n):
            zf.writestr(f"d/{i:06d}.txt", b"%d" % i)
    site = serve({"/big.zip": buf.getvalue()})
    rz = RemoteZip(f"http://127.0.0.1:{site.port}/big.zip")
    assert sum(1 for _ in rz.iter_members()) == n  # streaming path, no index kept
    assert rz._entries == n
    assert rz.read_member("d/065599.txt") == b"65599"


def test_forced_zip64_local_headers(serve) -> None:
    blob = _make_zip(PAYLOAD, zip64=True)
    site = serve({"/z.zip": blob})
    rz = RemoteZip(f"http://127.0.0.1:{site.port}/z.zip")
    assert rz.read_member("a/two.jpg") == PAYLOAD["a/two.jpg"]


def test_central_entry_zip64_extra_parsed() -> None:
    name = b"huge.jpg"
    extra = struct.pack("<HHQQQ", 1, 24, 6 << 32, 5 << 32, 7 << 32)  # usize, csize, offset
    hdr = struct.pack(
        "<4s6H3I5H2I", b"PK\x01\x02", 45, 45, 0, 8, 0, 0, 123,
        0xFFFFFFFF, 0xFFFFFFFF, len(name), len(extra), 0, 0, 0, 0, 0xFFFFFFFF,
    )  # fmt: skip
    ms, used = parse_central_directory(hdr + name + extra)
    assert used == len(hdr + name + extra)
    assert (ms[0].size, ms[0].compressed_size, ms[0].offset) == (6 << 32, 5 << 32, 7 << 32)
    assert parse_central_directory(hdr + name)[1] == 0  # extra missing: partial, not consumed
    bad = struct.pack("<HH", 9, 0)  # placeholder values but no ZIP64 extra id
    bad_hdr = hdr[:28] + struct.pack("<HH", len(name), len(bad)) + hdr[32:]
    with pytest.raises(ZipFormatError):
        parse_central_directory(bad_hdr + name + bad)


def test_partial_entry_left_for_next_window() -> None:
    hdr = struct.pack(
        "<4s6H3I5H2I", b"PK\x01\x02", 20, 20, 0, 0, 0, 0, 0, 0, 0, 10, 0, 0, 0, 0, 0, 0
    )
    ms, used = parse_central_directory(hdr + b"abc")
    assert ms == [] and used == 0
    ms, used = parse_central_directory(hdr + b"abcdefghij" + hdr[:10])
    assert [m.name for m in ms] == ["abcdefghij"] and used == len(hdr) + 10


def test_redirect_to_second_host_keeps_range_and_is_guarded(serve) -> None:
    blob = _make_zip(PAYLOAD)
    store = serve({"/x.zip": blob})
    front = serve({}, redirect_to=f"http://localhost:{store.port}")
    seen: list[str] = []
    _http.set_harvest_hooks(seen.append, None, None)
    rz = RemoteZip(f"http://127.0.0.1:{front.port}/x.zip")
    assert rz.read_member("b/three.txt") == PAYLOAD["b/three.txt"]
    assert "localhost" in seen and all(r.startswith("bytes=") for r in store.log)


def test_redirect_to_refused_host_stops_before_body(serve) -> None:
    store = serve({"/x.zip": _make_zip(PAYLOAD)})
    front = serve({}, redirect_to=f"http://localhost:{store.port}")

    def guard(host: str) -> None:
        if host == "localhost":
            raise PermissionError("host reserved (D8)")

    _http.set_harvest_hooks(guard, None, None)
    rz = RemoteZip(f"http://127.0.0.1:{front.port}/x.zip")
    with pytest.raises(PermissionError):
        rz.members()
    assert rz.bytes_transferred == 0


def test_tar_is_not_random_access() -> None:
    for u in ("https://zenodo.org/r/1/files/s.tar", "https://x.org/a.tar.gz?download=1"):
        with pytest.raises(NotRandomAccess, match="central directory"):
            open_remote_archive(u)
    assert isinstance(open_remote_archive("https://x.org/a.zip"), RemoteZip)


def test_extract_to_writes_atomically(serve, tmp_path: Path) -> None:
    site = serve({"/x.zip": _make_zip(PAYLOAD)})
    rz = RemoteZip(f"http://127.0.0.1:{site.port}/x.zip")
    out = tmp_path / "o" / "two.jpg"
    assert rz.extract_to("a/two.jpg", out) == 15000
    assert out.read_bytes() == PAYLOAD["a/two.jpg"]
    assert not list(out.parent.glob("*.part"))
    assert zlib.crc32(out.read_bytes()) == rz._member("a/two.jpg").crc
