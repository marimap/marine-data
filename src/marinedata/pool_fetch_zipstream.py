"""Streaming unzip for ``pool fetch`` kind ``zip_stream`` (r12a, D13).

PANGAEA serves ``/dataset/<id>/allfiles.zip`` with no Content-Length and ignores Range, so the
archive can only be read front to back. :func:`stream_members` walks the local file headers of a
non-seekable byte stream (stdlib only: ``zlib`` + ``struct``) and yields only the members the
caller wants; every other member is skipped or decompressed-and-dropped, never stored.

Handled: stored and deflated members, general-purpose flag bit 3 (data descriptor, with or
without the optional signature, 4- or 8-byte sizes), ZIP64 extra fields in the local header, UTF-8
names. Encrypted members and other methods are reported (not silently skipped). CRC-32 is checked
for every member that is returned. The walk ends at the first central-directory record.
"""

from __future__ import annotations

import struct
import zlib
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from typing import Any

CHUNK = 1 << 20
READ_AHEAD = 1 << 16  # header reads over-ask by at most this much
SIG_LOCAL = b"PK\x03\x04"
SIG_CENTRAL = (b"PK\x01\x02", b"PK\x05\x06", b"PK\x06\x06", b"PK\x05\x07")
SIG_DD = b"PK\x07\x08"
_LOCAL = struct.Struct("<4s5H3I2H")  # sig ver flags method time date crc csize usize nlen xlen
_U32_MAX = 0xFFFFFFFF


class ZipStreamError(RuntimeError):
    """The stream is not a zip we can walk (truncated, bad header, unsupported layout)."""


@dataclass(frozen=True)
class StreamedMember:
    name: str
    data: bytes | None  # None when ``error`` is set
    error: str | None = None


class _Buf:
    """Pushback reader over ``resp.read``."""

    def __init__(self, resp: Any) -> None:
        self._resp = resp
        self._b = bytearray()
        self._eof = False

    def read(self, n: int) -> bytes:
        while len(self._b) < n and not self._eof:
            chunk = self._resp.read(max(n - len(self._b), READ_AHEAD))
            if not chunk:
                self._eof = True
            else:
                self._b += chunk
        out = bytes(self._b[:n])
        del self._b[:n]
        return out

    def more(self, n: int) -> bytes:
        """Up to ``n`` bytes, at least one unless the stream ended (never waits to fill ``n``)."""
        if not self._b and not self._eof:
            chunk = self._resp.read(n)
            if not chunk:
                self._eof = True
            self._b += chunk
        out = bytes(self._b[:n])
        del self._b[:n]
        return out

    def exact(self, n: int) -> bytes:
        data = self.read(n)
        if len(data) < n:
            raise ZipStreamError("zip stream truncated")
        return data

    def unread(self, data: bytes) -> None:
        self._b[:0] = data


def _zip64_sizes(extra: bytes, csize: int, usize: int) -> tuple[int, int, bool]:
    pos = 0
    while pos + 4 <= len(extra):
        tag, size = struct.unpack_from("<HH", extra, pos)
        body = extra[pos + 4 : pos + 4 + size]
        if tag == 0x0001:
            vals = list(struct.unpack_from(f"<{len(body) // 8}Q", body))
            if usize == _U32_MAX and vals:
                usize = vals.pop(0)
            if csize == _U32_MAX and vals:
                csize = vals.pop(0)
            return csize, usize, True
        pos += 4 + size
    return csize, usize, False


def _descriptor(buf: _Buf, consumed: int, total: int) -> int:
    """Consume a data descriptor after a member of ``consumed`` / ``total`` bytes; returns crc."""
    head = buf.read(24)
    off = 4 if head[:4] == SIG_DD else 0
    for fmt, width in (("<III", 12), ("<IQQ", 20)):
        if len(head) >= off + width:
            crc, c, u = struct.unpack_from(fmt, head, off)
            if c == consumed and u == total:
                buf.unread(head[off + width :])
                return int(crc)
    raise ZipStreamError("data descriptor does not match the member just read")


def _read_deflated(
    buf: _Buf, keep: bool, csize: int | None, max_member: int
) -> tuple[bytes, int, int, int]:
    """(data, compressed bytes, total bytes, crc). ``csize`` None = size unknown (descriptor)."""
    d = zlib.decompressobj(-15)
    out = bytearray()
    consumed = total = crc = 0
    while not d.eof:
        want = CHUNK if csize is None else min(CHUNK, csize - consumed)
        chunk = buf.more(want) if want > 0 else b""
        if not chunk:
            raise ZipStreamError("zip stream truncated inside a deflated member")
        data = chunk
        while data and not d.eof:
            piece = d.decompress(data, CHUNK)
            total += len(piece)
            crc = zlib.crc32(piece, crc)
            if total > max_member:
                raise ZipStreamError(f"member larger than {max_member} bytes")
            if keep:
                out += piece
            data = d.unconsumed_tail
        if d.eof:
            consumed += len(chunk) - len(d.unused_data)
            buf.unread(d.unused_data)
        else:
            consumed += len(chunk)
    return bytes(out), consumed, total, crc


def _read_stored_unsized(buf: _Buf, max_member: int) -> tuple[bytes, int]:
    """Stored member with a data descriptor: scan for the signature whose size equals the offset."""
    acc = bytearray()
    start = 0
    eof = False
    while True:
        i = acc.find(SIG_DD, start)
        resume = max(0, len(acc) - 3)
        while i != -1:
            if len(acc) < i + 24 and not eof:
                resume = i  # the descriptor may continue in the next chunk
                break
            head = bytes(acc[i + 4 : i + 24])
            for fmt, width in (("<III", 12), ("<IQQ", 20)):
                if len(head) >= width:
                    crc, c, u = struct.unpack_from(fmt, head)
                    if c == i and u == i:
                        buf.unread(bytes(acc[i + 4 + width :]))
                        return bytes(acc[:i]), int(crc)
            i = acc.find(SIG_DD, i + 1)
        if eof:
            raise ZipStreamError("zip stream truncated inside a stored member")
        more = buf.more(CHUNK)
        eof = not more
        start = resume
        acc += more
        if len(acc) > max_member + 64:
            raise ZipStreamError(f"member larger than {max_member} bytes")


def stream_members(
    resp: Any, want: Callable[[str], bool], max_member: int = 256 << 20
) -> Iterator[StreamedMember]:
    """Yield each wanted member (data or per-member error) in archive order."""
    buf = _Buf(resp)
    while True:
        sig = buf.read(4)
        if sig in SIG_CENTRAL or not sig:
            return
        if sig != SIG_LOCAL:
            raise ZipStreamError(f"unexpected record signature {sig!r}")
        hdr = _LOCAL.unpack(sig + buf.exact(_LOCAL.size - 4))
        _, _, flags, method, _, _, crc, csize, usize, nlen, xlen = hdr
        raw = buf.exact(nlen)
        name = raw.decode("utf-8" if flags & 0x800 else "cp437", errors="replace")
        csize, usize, _ = _zip64_sizes(buf.exact(xlen), csize, usize)
        keep = want(name) and not name.endswith("/")
        has_dd = bool(flags & 0x8)
        if flags & 0x1 or method not in (0, 8):
            if has_dd:
                raise ZipStreamError(
                    f"{name}: unsupported member (method {method}, flags {flags:#x})"
                )
            _skip(buf, csize)
            if keep:
                yield StreamedMember(name, None, f"unsupported_zip_member: method {method}")
            continue
        if method == 0 and not has_dd:
            data = buf.exact(csize) if keep else b""
            if not keep:
                _skip(buf, csize)
            got = zlib.crc32(data) if keep else 0
            want_crc = crc
        elif method == 8 and not has_dd and not keep:
            _skip(buf, csize)
            continue
        elif method == 0:
            data, want_crc = _read_stored_unsized(buf, max_member)
            got = zlib.crc32(data)
        else:
            data, used, total, got = _read_deflated(
                buf, keep, None if has_dd else csize, max_member
            )
            want_crc = _descriptor(buf, used, total) if has_dd else crc
        if keep:
            if got != want_crc:
                yield StreamedMember(name, None, "crc_mismatch")
            else:
                yield StreamedMember(name, data)


def _skip(buf: _Buf, n: int) -> None:
    while n > 0:
        got = buf.read(min(n, CHUNK))
        if not got:
            raise ZipStreamError("zip stream truncated while skipping a member")
        n -= len(got)
