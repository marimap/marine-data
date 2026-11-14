"""Read single members out of a remote zip with HTTP Range requests (no whole-archive download).

The pool needs a thin slice of very large archives (Seatizen session zips, sweet-corals on
HF). :class:`RemoteZip` reads the end-of-central-directory record (and the ZIP64 record) from
the tail, streams the central directory in bounded windows, and fetches only the byte range
of each selected member. Every request goes through ``_http.open_url`` so the T2 policy guard,
header observer, rate limiter and generic User-Agent apply. Gates RAISE:

* a server that answers a Range request with 200 (ignores Range) -> :class:`RangeNotSupported`,
  never a silent full download;
* a redirect to a host the policy guard refuses (Zenodo / HF 302 to object storage) -> the
  guard's own exception, raised before any body byte is read;
* encrypted members, or a method other than stored/deflate/LZMA -> :class:`UnsupportedMember`;
* a CRC32 or size mismatch -> :class:`CrcMismatch`.

Tar archives have no central directory: :func:`open_remote_archive` raises
:class:`NotRandomAccess` for them with the reason.
"""

from __future__ import annotations

import bisect
import lzma
import os
import re
import struct
import urllib.parse
import zlib
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path
from types import ModuleType
from typing import Any

from . import _http

TAIL_BYTES = 128 * 1024  # first request: enough for EOCD + locator + a ~64 KiB comment
CD_WINDOW = 4 * 1024 * 1024  # central-directory read window: bounds memory for 100k+ entries
DEFAULT_GAP_BYTES = 64 * 1024  # merge two selected members when the unwanted gap is this small
DEFAULT_MAX_BATCH_BYTES = 64 * 1024 * 1024  # upper bound of one ranged request / buffer
DEFAULT_MAX_MEMBER_BYTES = 512 * 1024 * 1024

_EOCD_SIG = b"PK\x05\x06"
_LOC64_SIG = b"PK\x06\x07"
_EOCD64_SIG = b"PK\x06\x06"
_CD_SIG = b"PK\x01\x02"
_LOCAL_SIG = b"PK\x03\x04"
_CD_FIXED = struct.Struct("<4s6H3I5H2I")  # 46 bytes
_LOCAL_FIXED = struct.Struct("<4s5H3I2H")  # 30 bytes
_EOCD = struct.Struct("<4s4H2IH")  # 22 bytes
_CONTENT_RANGE = re.compile(r"bytes\s+(\d+)-(\d+)/(\d+|\*)")
_TAR_SUFFIXES = (".tar", ".tar.gz", ".tgz", ".tar.bz2", ".tar.xz", ".tbz2", ".txz")


class RemoteZipError(RuntimeError):
    """Base class: the remote archive cannot be read safely."""


class RangeNotSupported(RemoteZipError):
    """The server ignored (or mangled) a Range request; falling back to a full GET is refused."""


class NotRandomAccess(RemoteZipError):
    """Tar-like archive: no central directory, so members cannot be listed without a scan."""


class ZipFormatError(RemoteZipError):
    """Malformed or unsupported zip structure."""


class UnsupportedMember(RemoteZipError):
    """Encrypted member or compression method other than stored/deflate."""


class CrcMismatch(RemoteZipError):
    """Inflated bytes do not match the central directory's CRC32 or size."""


@dataclass(frozen=True, slots=True)
class ZipMember:
    name: str
    compressed_size: int
    size: int
    method: int  # 0 stored, 8 deflate
    offset: int  # of the local header
    crc: int
    flags: int


def _decode_name(raw: bytes, flags: int) -> str:
    return raw.decode("utf-8" if flags & 0x800 else "cp437")


def _zip64_extra(extra: bytes, usize: int, csize: int, offset: int) -> tuple[int, int, int]:
    """Replace 0xFFFFFFFF placeholders from the ZIP64 extra field (id 0x0001), in spec order."""
    pos = 0
    while pos + 4 <= len(extra):
        tag, ln = struct.unpack_from("<HH", extra, pos)
        body = extra[pos + 4 : pos + 4 + ln]
        pos += 4 + ln
        if tag != 0x0001:
            continue
        need = [usize == 0xFFFFFFFF, csize == 0xFFFFFFFF, offset == 0xFFFFFFFF]
        if len(body) < 8 * sum(need):
            raise ZipFormatError("truncated ZIP64 extra field")
        vals = iter(struct.unpack_from(f"<{sum(need)}Q", body))
        if need[0]:
            usize = next(vals)
        if need[1]:
            csize = next(vals)
        if need[2]:
            offset = next(vals)
        return usize, csize, offset
    if 0xFFFFFFFF in (usize, csize, offset):
        raise ZipFormatError("ZIP64 placeholder without a ZIP64 extra field")
    return usize, csize, offset


def parse_central_directory(buf: bytes) -> tuple[list[ZipMember], int]:
    """Parse whole entries from ``buf``; return (members, bytes consumed). A trailing partial
    entry is left unconsumed so the caller can extend the window."""
    out: list[ZipMember] = []
    pos = 0
    while len(buf) - pos >= _CD_FIXED.size:
        (
            sig,
            _vm,
            _vn,
            flags,
            method,
            _t,
            _d,
            crc,
            csize,
            usize,
            nlen,
            elen,
            clen,
            _dk,
            _ia,
            _ea,
            off,
        ) = _CD_FIXED.unpack_from(buf, pos)
        if sig != _CD_SIG:
            raise ZipFormatError(f"bad central directory signature at +{pos}")
        end = pos + _CD_FIXED.size + nlen + elen + clen
        if end > len(buf):
            break
        base = pos + _CD_FIXED.size
        name = _decode_name(buf[base : base + nlen], flags)
        usize, csize, off = _zip64_extra(buf[base + nlen : base + nlen + elen], usize, csize, off)
        out.append(ZipMember(name, csize, usize, method, off, crc, flags))
        pos = end
    return out, pos


LZMA_METHOD = 14


def _lzma_inflate(m: ZipMember, data: bytes) -> bytes:
    """Zip method 14: ``version(2) props_size(2) props(5) raw LZMA1``. Flag bit 1 only says the
    stream ends with an end marker; the raw decoder handles both forms, the size is checked."""
    if len(data) < 9:
        raise ZipFormatError(f"{m.name}: short LZMA header")
    psize = int.from_bytes(data[2:4], "little")
    props = data[4 : 4 + psize]
    if psize != 5 or len(props) != 5 or props[0] >= 9 * 5 * 5:
        raise ZipFormatError(f"{m.name}: bad LZMA properties")
    lc_lp_pb = props[0]
    flt = {
        "id": lzma.FILTER_LZMA1,
        "lc": lc_lp_pb % 9,
        "lp": (lc_lp_pb // 9) % 5,
        "pb": lc_lp_pb // 45,
        "dict_size": max(int.from_bytes(props[1:5], "little"), 4096),
    }
    d = lzma.LZMADecompressor(format=lzma.FORMAT_RAW, filters=[flt])
    try:
        out = d.decompress(data[4 + psize :], m.size + 1)
    except lzma.LZMAError as exc:
        raise ZipFormatError(f"{m.name}: LZMA stream error: {exc}") from exc
    if len(out) > m.size:
        raise CrcMismatch(f"{m.name}: inflated data longer than declared size {m.size}")
    return out


class RemoteZip:
    """Random access to one remote zip. ``http`` is the module providing ``open_url``."""

    def __init__(
        self,
        url: str,
        http: ModuleType | Any = _http,
        *,
        gap_bytes: int = DEFAULT_GAP_BYTES,
        max_batch_bytes: int = DEFAULT_MAX_BATCH_BYTES,
        max_member_bytes: int = DEFAULT_MAX_MEMBER_BYTES,
    ) -> None:
        self.url = url
        self._http = http
        self.gap_bytes = gap_bytes
        self.max_batch_bytes = max_batch_bytes
        self.max_member_bytes = max_member_bytes
        self.requests = 0
        self.bytes_transferred = 0
        self.size = 0
        self._cd_offset = 0
        self._cd_size = 0
        self._entries = 0
        self._index: dict[str, ZipMember] | None = None
        self._offsets: list[int] = []
        self._opened = False

    # ---- transport ---------------------------------------------------------------------
    def _fetch(self, range_value: str) -> tuple[bytes, int, int]:
        """One ranged GET. Returns (body, first byte position, total size)."""
        resp = self._http.open_url(self.url, headers={"Range": range_value})
        try:
            self.requests += 1
            self._check_final_host(resp)
            status = getattr(resp, "status", None) or resp.getcode()
            if status != 206:
                raise RangeNotSupported(
                    f"{self.url}: server answered {status} to Range {range_value} "
                    "(Range ignored); refusing a full download"
                )
            m = _CONTENT_RANGE.fullmatch((resp.headers.get("Content-Range") or "").strip())
            if not m or m.group(3) == "*":
                raise RangeNotSupported(f"{self.url}: 206 without a usable Content-Range")
            first, last, total = int(m.group(1)), int(m.group(2)), int(m.group(3))
            body = resp.read(last - first + 2)  # one byte over: detect an over-long body
            if len(body) != last - first + 1:
                raise RangeNotSupported(f"{self.url}: body length {len(body)} != Content-Range")
            self.bytes_transferred += len(body)
            return body, first, total
        finally:
            resp.close()

    def _check_final_host(self, resp: Any) -> None:
        """A 302 to object storage lands on another host: apply the policy guard/observer to it
        before reading a byte (``open_url`` only checked the original host)."""
        final = getattr(resp, "url", None) or (resp.geturl() if hasattr(resp, "geturl") else None)
        if not final:
            return
        host = urllib.parse.urlsplit(final).hostname or ""
        if host == (urllib.parse.urlsplit(self.url).hostname or ""):
            return
        guard = getattr(self._http, "_HARVEST_GUARD", None)
        if guard is not None:
            guard(host)
        observer = getattr(self._http, "_HARVEST_OBSERVER", None)
        if observer is not None:
            observer(host, {k.lower(): v for k, v in resp.headers.items()})

    def _range(self, start: int, end_exclusive: int) -> bytes:
        body, first, _ = self._fetch(f"bytes={start}-{end_exclusive - 1}")
        if first != start:
            raise RangeNotSupported(f"{self.url}: asked {start}, got {first}")
        return body

    # ---- structure ---------------------------------------------------------------------
    def open(self) -> RemoteZip:
        if self._opened:
            return self
        tail, first, total = self._fetch(f"bytes=-{TAIL_BYTES}")
        self.size = total
        i = tail.rfind(_EOCD_SIG)
        while i >= 0 and (len(tail) - i < _EOCD.size):
            i = tail.rfind(_EOCD_SIG, 0, i)
        if i < 0:
            raise ZipFormatError(
                f"{self.url}: no end-of-central-directory record in the last {len(tail)} bytes"
            )
        (_s, _d, _dc, _en, entries, cd_size, cd_off, _cl) = _EOCD.unpack_from(tail, i)
        if (
            0xFFFF in (entries,)
            or 0xFFFFFFFF in (cd_size, cd_off)
            or tail[max(0, i - 20) : i][:4] == _LOC64_SIG
        ):
            entries, cd_size, cd_off = self._read_zip64(tail, first, i)
        self._entries, self._cd_size, self._cd_offset = entries, cd_size, cd_off
        if cd_off + cd_size > total:
            raise ZipFormatError(f"{self.url}: central directory outside the file")
        self._opened = True
        return self

    def _read_zip64(self, tail: bytes, first: int, eocd_at: int) -> tuple[int, int, int]:
        loc = tail[eocd_at - 20 : eocd_at] if eocd_at >= 20 else b""
        if len(loc) != 20 or loc[:4] != _LOC64_SIG:
            raise ZipFormatError(f"{self.url}: ZIP64 values but no ZIP64 locator")
        (_sig, _disk, rec_off, _n) = struct.unpack("<4sIQI", loc)
        rec = self._range(rec_off, rec_off + 56)
        if rec[:4] != _EOCD64_SIG:
            raise ZipFormatError(f"{self.url}: bad ZIP64 end-of-central-directory record")
        entries, cd_size, cd_off = struct.unpack_from("<QQQ", rec, 32)
        return entries, cd_size, cd_off

    def iter_members(self) -> Iterator[ZipMember]:
        """Stream the central directory in ``CD_WINDOW`` slices (bounded memory)."""
        self.open()
        pos, end = self._cd_offset, self._cd_offset + self._cd_size
        pending = b""
        seen = 0
        while pos < end or pending:
            if pos < end:
                take = min(CD_WINDOW, end - pos)
                pending += self._range(pos, pos + take)
                pos += take
            members, used = parse_central_directory(pending)
            if used == 0 and pos >= end:
                raise ZipFormatError(f"{self.url}: truncated central directory")
            pending = pending[used:]
            for m in members:
                seen += 1
                yield m
        if seen != self._entries:
            raise ZipFormatError(f"{self.url}: {seen} entries parsed, EOCD says {self._entries}")

    def members(self) -> list[ZipMember]:
        """All members (cached). Memory is one small record per entry."""
        if self._index is None:
            items = list(self.iter_members())
            self._index = {m.name: m for m in items}
            self._offsets = sorted(m.offset for m in items)
        return list(self._index.values())

    def _member(self, name: str) -> ZipMember:
        self.members()
        assert self._index is not None
        try:
            return self._index[name]
        except KeyError:
            raise KeyError(f"{self.url}: no member {name!r}") from None

    def _end_of(self, m: ZipMember) -> int:
        """Exclusive upper bound of ``m``'s bytes: the next local header, or the directory."""
        i = bisect.bisect_right(self._offsets, m.offset)
        return self._offsets[i] if i < len(self._offsets) else self._cd_offset

    # ---- reading -----------------------------------------------------------------------
    def read_member(self, name: str) -> bytes:
        return next(iter(self.read_members([name])))[1]

    def read_members(self, names: Sequence[str]) -> Iterator[tuple[str, bytes]]:
        """Yield (name, bytes) in archive order, merging nearby members into one request."""
        chosen = sorted({self._member(n) for n in names}, key=lambda m: m.offset)
        batch: list[ZipMember] = []
        for m in chosen:
            self._guard_member(m)
            if batch and not self._can_merge(batch[-1], batch[0], m):
                yield from self._read_batch(batch)
                batch = []
            batch.append(m)
        if batch:
            yield from self._read_batch(batch)

    def _guard_member(self, m: ZipMember) -> None:
        if m.flags & 0x1 or m.flags & 0x40:
            raise UnsupportedMember(f"{m.name}: encrypted member")
        if m.method not in (0, 8, LZMA_METHOD):
            raise UnsupportedMember(
                f"{m.name}: compression method {m.method} (only stored/deflate/LZMA)"
            )
        if m.size > self.max_member_bytes or m.compressed_size > self.max_member_bytes:
            raise UnsupportedMember(f"{m.name}: {m.size} bytes exceeds max_member_bytes")

    def _can_merge(self, prev: ZipMember, head: ZipMember, nxt: ZipMember) -> bool:
        gap = nxt.offset - self._end_of(prev)
        span = self._end_of(nxt) - head.offset
        return 0 <= gap <= self.gap_bytes and span <= self.max_batch_bytes

    def _read_batch(self, batch: list[ZipMember]) -> Iterator[tuple[str, bytes]]:
        start = batch[0].offset
        buf = self._range(start, self._end_of(batch[-1]))
        for m in batch:
            lo = m.offset - start
            hi = self._end_of(m) - start
            yield m.name, self._inflate(m, buf[lo:hi])

    def _inflate(self, m: ZipMember, chunk: bytes) -> bytes:
        if len(chunk) < _LOCAL_FIXED.size:
            raise ZipFormatError(f"{m.name}: short local header")
        sig, *_rest, nlen, elen = _LOCAL_FIXED.unpack_from(chunk)
        if sig != _LOCAL_SIG:
            raise ZipFormatError(f"{m.name}: bad local header signature at {m.offset}")
        data = chunk[_LOCAL_FIXED.size + nlen + elen :][: m.compressed_size]
        if len(data) != m.compressed_size:
            raise ZipFormatError(f"{m.name}: data shorter than the central directory says")
        if m.method == 0:
            out = data
        elif m.method == LZMA_METHOD:
            out = _lzma_inflate(m, data)
        else:
            d = zlib.decompressobj(-15)
            out = d.decompress(data, m.size + 1)
            if d.unconsumed_tail or not d.eof:
                raise CrcMismatch(f"{m.name}: inflated data longer than declared size {m.size}")
        if len(out) != m.size or (zlib.crc32(out) & 0xFFFFFFFF) != m.crc:
            raise CrcMismatch(f"{m.name}: size/CRC32 mismatch after inflate")
        return out

    def extract_to(self, name: str, dest: Path) -> int:
        """Write one member to ``dest`` (tmp + rename; nothing is left behind on failure)."""
        data = self.read_member(name)
        dest = Path(dest)
        dest.parent.mkdir(parents=True, exist_ok=True)
        tmp = dest.with_name(dest.name + ".part")
        try:
            tmp.write_bytes(data)
            os.replace(tmp, dest)
        finally:
            tmp.unlink(missing_ok=True)
        return len(data)


def open_remote_archive(url: str, http: ModuleType | Any = _http, **kw: Any) -> RemoteZip:
    """Zip -> :class:`RemoteZip`; tar-like -> :class:`NotRandomAccess` with the reason."""
    path = urllib.parse.urlsplit(url).path.lower()
    if path.endswith(_TAR_SUFFIXES):
        raise NotRandomAccess(
            f"{url}: tar has no central directory; listing members needs a sequential scan of "
            "the "
            "whole archive, which this reader refuses (ingest it whole instead)"
        )
    return RemoteZip(url, http, **kw)
