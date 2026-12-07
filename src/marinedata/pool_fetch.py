"""``marinedata pool fetch``: download a sampled pool selection into a pool directory (r5).

Input rows: ``source_id, item_id, url, member, kind`` with ``kind`` one of

* ``file``       -- ``url`` is the image itself (HF resolve, PANGAEA, ...);
* ``zip_member`` -- ``url`` is a zip, ``member`` the entry (``a.zip#path`` -> ``path``), read over
  HTTP Range with nearby members coalesced (:class:`RemoteZip`); no whole-zip download;
* ``tar_member`` -- ``url`` is ONE tar shard, streamed once; ``member`` is the entry wanted. Rows
  not found in the shard get status ``not_in_shard`` (the shard is a trial slice).

Every request goes through ``_http.open_url`` (harvest guard, rate limiter, redirect targets
policy-checked before connecting). Body bytes are counted and capped (:mod:`pool_fetch_io`).
Output under ``--out``: ``images/<source>/<sha[:2]>/<sha256>.<ext>``, per-source resumable
``fetch-status-<source>.jsonl`` + ``fetch-ledger-<source>.json``, merged ``fetch-status.parquet``.
* ``tar_stream`` -- NO ``url`` (NCRMP): the source's tar shards come from a shard resolver (the
  ingest spec's repo + ``include``); every shard is streamed once, front to back, the rows'
  members are kept (resized like any image) and the rest is discarded unwritten; a finished shard
  is skipped on re-run. Rows in no shard get ``not_in_shard`` -- unless a shard errored, then
  ``fetch_failed`` (resumable). ``tar_member`` rows with an empty url are read as ``tar_stream``.
* ``zip_stream`` -- ``url`` is a zip that cannot be range-read (PANGAEA ``allfiles.zip``: no
  Content-Length, Range ignored). Streamed once, front to back, by :mod:`pool_fetch_zipstream`;
  only the rows' members are kept, the rest is discarded unwritten. Rows not in the archive get
  ``not_in_zip``. ``dataset_cap`` bounds the wire bytes of one archive (``cap_reached`` for the
  rows left); a finished archive is skipped on re-run; >= ``MIN_STREAM_INTERVAL_S`` between
  archives.

Every row ends with a status and, unless fetched, an ``excluded_reason`` -- none is dropped.
"""

from __future__ import annotations

import hashlib
import http.client
import json
import os
import re
import tarfile
import time
import urllib.error
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

from .adapters import _http
from .adapters.remote_zip import RemoteZip, RemoteZipError
from .harvest.policy import HarvestRefused, PolicyMissing
from .pool_fetch_guard import MAX_ROW_RETRIES, HostLocks, backoff_delay, host_of, is_throttle
from .pool_fetch_io import CapReached, CountingHttp, WireCounter
from .pool_fetch_ledger import ledger_flush
from .pool_fetch_net import NetworkDownTimeout, is_network_down, tcp_probe, wait_for_connectivity
from .pool_fetch_resize import (
    DECODE_FAILED,
    DISK_LOW,
    DecodeFailed,
    DiskLow,
    ResizeSpec,
    check_free,
    resize_image,
)
from .pool_fetch_retry import MAX_RESUME_RETRIES, exhausted, next_retries
from .pool_fetch_shards import HF_HOST, ShardResolver, ShardState
from .pool_fetch_zipstream import StreamedMember, ZipStreamError, stream_members

FETCHED, FAILED, CAP, NOT_IN_SHARD = "fetched", "fetch_failed", "cap_reached", "not_in_shard"
NOT_IN_ZIP = "not_in_zip"
EXCLUDED = "excluded"  # a recorded excluded_reason, nothing to fetch (the zip does not exist)
NO_ZIP_REASON = "pangaea_no_allfiles_zip"
DEADLINE_REASON = "pangaea_deadline"  # per-image run hit its deadline; resumable (not "done")
STREAM_DROPPED_REASON = "stream_dropped"  # zip stream died mid-read; not re-streamed (r20)
UNAVAILABLE_REASON = "pangaea_unavailable"  # still 503 after 30 min (recall window); resumable
RESUMABLE_REASONS = (DEADLINE_REASON, UNAVAILABLE_REASON)
_HTTP_404 = "HTTPError: HTTP Error 404"
KINDS = ("file", "zip_member", "tar_member", "zip_stream", "tar_stream")
MIN_STREAM_INTERVAL_S = 1.0
ZIP_READ_TIMEOUT_S = 300  # socket read timeout of a streamed archive (r18; was 120)
MAX_TIMEOUT_FAILURES = 2  # a row that timed out mid-stream is retried once, then stays failed
CHUNK = 1 << 20
ZIP_BATCH = 50
MAX_MEMBER = 256 << 20
MAX_CONSECUTIVE_FAILURES = 25
_EXT = re.compile(r"\.[A-Za-z0-9]{1,5}$")


@dataclass(frozen=True)
class FetchRow:
    source_id: str
    item_id: str
    url: str
    member: str
    kind: str

    @property
    def key(self) -> str:
        return f"{self.item_id}\t{self.member}"


Installer = Callable[[str], None]  # called once per source; raises HarvestRefused/PolicyMissing


class StatusLog:
    """Append-only per-source JSONL + a byte ledger, so a re-run resumes where it stopped."""

    def __init__(self, out: Path, source: str) -> None:
        self.path = out / f"fetch-status-{source}.jsonl"
        self.ledger = out / f"fetch-ledger-{source}.json"
        self.rows: dict[str, dict[str, Any]] = {}
        self.session: set[str] = set()  # keys written by this run
        if self.path.is_file():
            for line in self.path.read_text().splitlines():
                if line.strip():
                    rec = json.loads(line)
                    self.rows[f"{rec['item_id']}\t{rec['member']}"] = rec  # last record wins

    def wire_bytes(self) -> int:
        if not self.ledger.is_file():
            return 0
        return int(json.loads(self.ledger.read_text()).get("wire_bytes", 0))

    def save_ledger(self, used: int) -> None:
        self.ledger.write_text(json.dumps({"wire_bytes": used}) + "\n")

    def done(self, row: FetchRow, out: Path) -> bool:
        rec = self.rows.get(row.key)
        if exhausted(rec):
            return True  # a transient failure that used its 2 resume retries (r22): stays failed
        return bool(
            rec
            and rec["excluded_reason"] not in RESUMABLE_REASONS
            and rec["status"] in (FETCHED, NOT_IN_SHARD, NOT_IN_ZIP, EXCLUDED)
            and _present(rec, out)
        )

    def known_missing_zip(self, url: str) -> bool:
        """True when this archive url is already recorded as 404 (also the pre-r15 records)."""
        base = url.split("?")[0]
        return any(
            rec["url"] == base
            and (
                rec["excluded_reason"] == NO_ZIP_REASON
                or str(rec["excluded_reason"]).startswith(_HTTP_404)
            )
            for rec in self.rows.values()
        )

    def add(self, row: FetchRow, status: str, **extra: Any) -> dict[str, Any]:
        prev = self.rows.get(row.key)
        reason = extra.get("reason", status)
        rec = {
            "source_id": row.source_id,
            "item_id": row.item_id,
            "member": row.member,
            "url": row.url.split("?")[0],
            "status": status,
            "excluded_reason": "" if status == FETCHED else extra.pop("reason", status),
            "image_sha256": extra.pop("sha256", ""),
            "bytes": extra.pop("size", 0),
            "path": extra.pop("path", ""),
        }
        rec.update(
            extra
        )  # resize metadata: orig_sha256, orig_bytes, orig_width, ..., width, height
        if status == FAILED:
            rec["retries"] = next_retries(prev, str(reason))
        self.rows[row.key] = rec
        self.session.add(row.key)
        with self.path.open("a") as fh:
            fh.write(json.dumps(rec, sort_keys=True) + "\n")
        return rec


def timeout_failures(rec: dict[str, Any] | None) -> int:
    """How often this row failed on a read timeout (pre-r18 records carry no counter)."""
    if not rec or rec["status"] != FAILED:
        return 0
    if "timeout_failures" in rec:
        return int(rec["timeout_failures"])
    return int(str(rec["excluded_reason"]).lower().startswith("timeout"))


def _present(rec: dict[str, Any], out: Path) -> bool:
    return rec["status"] in (NOT_IN_SHARD, NOT_IN_ZIP, EXCLUDED) or bool(
        rec["path"] and (out / rec["path"]).is_file()
    )


def store_image(out: Path, source: str, member: str, data: bytes) -> tuple[str, str]:
    """Write ``data`` content-addressed; returns (sha256, path relative to ``out``)."""
    sha = hashlib.sha256(data).hexdigest()
    m = _EXT.search(member)
    rel = Path("images") / source / sha[:2] / f"{sha}{m.group(0).lower() if m else ''}"
    dest = out / rel
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name(dest.name + ".part")
    tmp.write_bytes(data)
    os.replace(tmp, dest)
    return sha, rel.as_posix()


def _read_all(resp: Any) -> bytes:
    parts: list[bytes] = []
    while chunk := resp.read(CHUNK):
        parts.append(chunk)
    return b"".join(parts)


def _reason(exc: BaseException) -> str:
    return f"{type(exc).__name__}: {str(exc)[:200]}"


class _DatasetCap(RuntimeError):
    """One archive spent its own byte budget (the source-wide cap may still have room)."""


class _CappedBody:
    """Response proxy that stops one archive after ``limit`` more wire bytes."""

    def __init__(self, inner: Any, counter: WireCounter, limit: int | None) -> None:
        self._inner, self._counter = inner, counter
        self._stop = None if limit is None else counter.used + limit

    def read(self, n: int = -1) -> bytes:
        if self._stop is None:
            return bytes(self._inner.read(n))
        room = self._stop - self._counter.used
        if room <= 0:  # budget spent: only more bytes (not the end of the body) is a breach
            if self._inner.read(1):
                raise _DatasetCap("dataset cap reached")
            return b""
        return bytes(self._inner.read(room if n is None or n < 0 else min(n, room)))


class _Run:
    def __init__(
        self,
        source: str,
        out: Path,
        counter: WireCounter,
        http: CountingHttp,
        dataset_cap: int | None = None,
        resize: ResizeSpec | None = None,
        min_free_bytes: int = 0,
    ) -> None:
        self.source, self.out, self.counter, self.http = source, out, counter, http
        self.dataset_cap = dataset_cap
        self.resize, self.min_free_bytes = resize, min_free_bytes
        self.log = StatusLog(out, source)
        self.failures = 0
        self.aborted: str | None = None
        self.shards: list[str] = []  # tar_stream: resolved once, after the harvest installer
        self.probe: Callable[[], bool] | None = None  # connectivity probe (tests inject one)

    def wait_online(self, sleep: Callable[[float], None], url: str | None = None) -> None:
        """Block until the network answers (60 s probes, <= 6 h): an outage is not a failed unit."""
        probe = self.probe or (lambda: tcp_probe(host_of(url) if url else HF_HOST))
        wait_for_connectivity(probe, sleep)

    def ok(self, row: FetchRow, data: bytes) -> None:
        check_free(self.out, self.min_free_bytes)  # raises DiskLow before anything is written
        meta: dict[str, Any] = {}
        member = row.member
        if self.resize is not None:  # raw bytes stay in memory; only the resized JPEG is stored
            try:
                data, meta = resize_image(data, self.resize)
            except DecodeFailed as exc:
                self.log.add(row, FAILED, reason=f"{DECODE_FAILED}: {exc}")
                self.log.save_ledger(self.counter.used)
                return
            member = "image.jpg"
        sha, rel = store_image(self.out, self.source, member, data)
        self.log.add(row, FETCHED, sha256=sha, path=rel, size=len(data), **meta)
        self.failures = 0
        self.log.save_ledger(self.counter.used)

    def fail(self, row: FetchRow, why: str, **extra: Any) -> None:
        self.log.add(row, FAILED, reason=why, **extra)

    def unit_failed(self) -> None:
        """A whole file / zip / shard failed; many in a row means the host is the problem."""
        self.failures += 1
        if self.failures >= MAX_CONSECUTIVE_FAILURES:
            self.aborted = f"aborted after {MAX_CONSECUTIVE_FAILURES} consecutive failed units"

    def fetch_file(self, row: FetchRow) -> None:
        with self.http.open_url(row.url) as resp:
            self.ok(row, _read_all(resp))

    def fetch_zip(self, url: str, rows: Sequence[FetchRow]) -> None:
        """Members are resolved from the zip's central directory: the exact entry name, else a
        UNIQUE basename match (Seatizen rows carry the bare file name); none -> ``not_in_zip``."""
        rz = RemoteZip(url, self.http).open()
        present = {m.name: m for m in rz.members()}
        base: dict[str, list[str]] = {}
        for name in present:
            base.setdefault(name.rsplit("/", 1)[-1], []).append(name)
        names: dict[str, FetchRow] = {}
        for r in rows:
            want = r.member.split("#", 1)[-1]
            hits = [want] if want in present else base.get(want.rsplit("/", 1)[-1], [])
            if not hits:
                self.log.add(r, NOT_IN_ZIP, reason=NOT_IN_ZIP)
            elif len(hits) > 1:
                self.fail(r, f"ambiguous_member_in_zip: {len(hits)} entries named {want}")
            elif hits[0] in names:
                self.fail(r, f"duplicate_member_in_zip: {hits[0]}")
            elif (m := present[hits[0]]).flags & 0x1 or m.method not in (0, 8, 14):
                self.fail(r, f"unsupported_zip_member: method {m.method}, flags {m.flags:#x}")
            else:
                names[hits[0]] = r
        want_names = list(names)
        for i in range(0, len(want_names), ZIP_BATCH):
            for name, data in rz.read_members(want_names[i : i + ZIP_BATCH]):
                self.ok(names[name], data)

    def exclude_all(self, rows: Sequence[FetchRow]) -> None:
        for r in rows:
            self.log.add(r, EXCLUDED, reason=NO_ZIP_REASON)
        self.log.save_ledger(self.counter.used)

    def fetch_zip_stream(self, url: str, rows: Sequence[FetchRow]) -> None:
        wanted = {r.member.split("#", 1)[-1]: r for r in rows}
        base: dict[str, list[str]] = {}
        for n in wanted:
            base.setdefault(n.rsplit("/", 1)[-1], []).append(n)
        seen: set[str] = set()

        def resolve(name: str) -> str | None:
            if name in wanted:
                return name
            hit = base.get(name.rsplit("/", 1)[-1], [])
            return hit[0] if len(hit) == 1 and hit[0] not in seen else None

        def record(m: StreamedMember) -> None:
            key = resolve(m.name)
            if key is None or key in seen:
                return
            seen.add(key)
            if m.error or m.data is None:
                self.fail(wanted[key], m.error or "fetch_failed")
            else:
                self.ok(wanted[key], m.data)

        if self.log.known_missing_zip(url):
            self.exclude_all(rows)
            return
        try:
            with self.http.open_url(url, timeout=ZIP_READ_TIMEOUT_S) as resp:
                body = _CappedBody(resp, self.counter, self.dataset_cap)
                for m in stream_members(body, lambda n: resolve(n) is not None, MAX_MEMBER):
                    record(m)
                    if len(seen) == len(wanted):
                        break  # everything wanted is in: close the connection, skip the rest
        except urllib.error.HTTPError as exc:
            if exc.code != 404:
                raise
            self.exclude_all(rows)  # no allfiles.zip for this dataset: next dataset
            return
        except _DatasetCap as exc:
            for key, r in wanted.items():
                if key not in seen:
                    self.log.add(r, CAP, reason=f"dataset_cap: {exc}")
            self.log.save_ledger(self.counter.used)
            return
        except TimeoutError as exc:  # mid-stream stall: unreached rows are retryable once
            for key, r in wanted.items():
                if key not in seen:
                    n = timeout_failures(self.log.rows.get(r.key)) + 1
                    self.fail(r, f"timeout: {_reason(exc)}", timeout_failures=n)
            self.log.save_ledger(self.counter.used)
            self.unit_failed()
            return
        except (http.client.HTTPException, ConnectionError, ValueError) as exc:
            # IncompleteRead / bad chunk framing / reset: the stream dropped. The unreached rows are
            # excluded (a re-stream can cost up to 63 GB for ~0.1 % of the pool), not retried.
            for key, r in wanted.items():
                if key not in seen:
                    self.log.add(
                        r, EXCLUDED, reason=f"{STREAM_DROPPED_REASON}: {_reason(exc)}"[:200]
                    )
            self.log.save_ledger(self.counter.used)
            return
        except ZipStreamError as exc:
            for key, r in wanted.items():
                if key not in seen:
                    self.fail(r, f"zip_stream_error: {_reason(exc)}")
            self.log.save_ledger(self.counter.used)
            return
        for key, r in wanted.items():
            if key not in seen:
                self.log.add(r, NOT_IN_ZIP, reason=NOT_IN_ZIP)
        self.log.save_ledger(self.counter.used)

    def fetch_tar(self, url: str, rows: Sequence[FetchRow]) -> None:
        wanted = {r.member: r for r in rows}
        seen: set[str] = set()
        with self.http.open_url(url) as resp, tarfile.open(fileobj=resp, mode="r|") as tf:
            for info in tf:
                row = wanted.get(info.name)
                if row is None or not info.isfile():
                    continue
                if info.size > MAX_MEMBER:
                    self.fail(row, f"member_too_large: {info.size}")
                else:
                    fh = tf.extractfile(info)
                    assert fh is not None
                    self.ok(row, fh.read())
                seen.add(info.name)
        for name, row in wanted.items():
            if name not in seen:
                self.log.add(row, NOT_IN_SHARD, reason="not_in_shard")

    def fetch_tar_stream(self, rows: Sequence[FetchRow], sleep: Callable[[float], None]) -> None:
        """Stream every unfinished shard once; keep the members the rows name (by member name)."""
        wanted = {r.member: r for r in rows if r.key not in self.log.session}
        state = ShardState(self.out, self.source)
        seen: set[str] = set()
        errors: list[str] = []
        first = True
        for shard in self.shards:
            if len(seen) == len(wanted):
                break
            if shard in state.done:
                continue
            if not first:
                sleep(MIN_STREAM_INTERVAL_S)  # one shard at a time, >= 1 s apart
            first = False
            try:
                self._stream_shard(shard, wanted, seen)
                state.mark(shard)
            except (urllib.error.URLError, tarfile.TarError, OSError) as exc:
                if is_throttle(exc) or is_network_down(exc):
                    raise  # throttle: backoff; network down: wait for it, the shard is re-read
                errors.append(f"{shard.rsplit('/', 1)[-1]}: {_reason(exc)}")
        for name, row in wanted.items():
            if name in seen:
                continue
            if errors:
                self.fail(row, f"shard_error: {'; '.join(errors)[:300]}")
            else:
                self.log.add(row, NOT_IN_SHARD, reason="not_in_shard")
        self.log.save_ledger(self.counter.used)

    def _stream_shard(self, url: str, wanted: dict[str, FetchRow], seen: set[str]) -> None:
        with self.http.open_url(url) as resp, tarfile.open(fileobj=resp, mode="r|") as tf:
            for info in tf:
                row = wanted.get(info.name)
                if row is None or info.name in seen or not info.isfile():
                    continue
                seen.add(info.name)
                if info.size > MAX_MEMBER:
                    self.fail(row, f"member_too_large: {info.size}")
                else:
                    fh = tf.extractfile(info)
                    assert fh is not None
                    self.ok(row, fh.read())
                if len(seen) == len(wanted):
                    return  # everything wanted is in: close the connection, skip the rest


def _with_backoff(
    run: _Run, kind: str, url: str | None, pending: list[FetchRow], sleep: Callable[[float], None]
) -> None:
    """Run one unit. A 503/429 is retried (Retry-After / exponential, 5 min cap), 3 times max; a
    network outage waits for connectivity and retries (not a failure); a refused presigned url is
    re-resolved (the unit re-opens the archive) at most twice."""
    attempt = refused = 0
    while True:
        todo = [r for r in pending if r.key not in run.log.session]
        if not todo:
            return
        try:
            if kind == "file":
                run.fetch_file(todo[0])
            elif kind == "zip_member":
                run.fetch_zip(str(url), todo)
            elif kind == "zip_stream":
                run.fetch_zip_stream(str(url), todo)
            elif kind == "tar_stream":
                run.fetch_tar_stream(todo, sleep)
            else:
                run.fetch_tar(str(url), todo)
            return
        except Exception as exc:
            if is_network_down(exc):
                run.wait_online(sleep, url)
                continue
            if isinstance(exc, _http.AccessRefused) and refused < MAX_RESUME_RETRIES:
                refused += 1
                continue
            if attempt >= MAX_ROW_RETRIES or not is_throttle(exc):
                raise
            sleep(backoff_delay(attempt, exc))
            attempt += 1


def _groups(rows: Sequence[FetchRow]) -> list[tuple[str, str | None, list[FetchRow]]]:
    """Work units in input order: one per file row, one per zip / tar url."""
    units: list[tuple[str, str | None, list[FetchRow]]] = []
    index: dict[tuple[str, str], list[FetchRow]] = {}
    for r in rows:
        if r.kind not in KINDS:
            raise ValueError(f"{r.source_id}/{r.item_id}: kind {r.kind!r} not in {KINDS}")
        if r.kind == "file":
            units.append(("file", None, [r]))
        elif r.kind == "tar_stream":
            if ("tar_stream", "") not in index:
                index[("tar_stream", "")] = []
                units.append(("tar_stream", None, index[("tar_stream", "")]))
            index[("tar_stream", "")].append(r)
        elif (r.kind, r.url) in index:
            index[(r.kind, r.url)].append(r)
        else:
            index[(r.kind, r.url)] = [r]
            units.append((r.kind, r.url, index[(r.kind, r.url)]))
    return units


def fetch_source(
    source: str,
    rows: Iterable[FetchRow],
    out: Path,
    max_bytes: int,
    *,
    installer: Installer | None = None,
    dataset_cap: int | None = None,
    resize: ResizeSpec | None = None,
    min_free_bytes: int = 0,
    shard_resolver: ShardResolver | None = None,
    stream_max_missing: float | None = None,
    http_module: Any = _http,
    sleep: Callable[[float], None] = time.sleep,
    probe: Callable[[], bool] | None = None,
) -> dict[str, Any]:
    """Fetch ``rows`` of one source under a byte cap that counts across re-runs of ``out``.

    One process per download host: a lock per host under ``out/.locks`` is taken before any
    request and ``HostLocked`` is raised if another process holds it.

    ``shard_resolver(source, http)`` lists the shard urls for ``tar_stream`` rows (required for
    them; they lock ``huggingface.co``). ``stream_max_missing`` (e.g. 0.10): when the FIRST
    ``zip_stream`` archive of this run ends with more than that share of its rows ``not_in_zip``,
    the process stops and every row left is ``fetch_failed`` with the reason (the basename
    assumption failed); the rows already logged stay.
    """
    out.mkdir(parents=True, exist_ok=True)
    rows = list(rows)
    hosts = {host_of(r.url) for r in rows}
    if any(r.kind == "tar_stream" for r in rows):
        if shard_resolver is None:
            raise ValueError("tar_stream rows need a shard_resolver")
        hosts.add(HF_HOST)
    with HostLocks(out, hosts):
        return _fetch_locked(
            source,
            rows,
            out,
            max_bytes,
            installer,
            http_module,
            sleep,
            dataset_cap,
            resize,
            min_free_bytes,
            shard_resolver,
            stream_max_missing,
            probe,
        )


def _fetch_locked(
    source: str,
    rows: list[FetchRow],
    out: Path,
    max_bytes: int,
    installer: Installer | None,
    http_module: Any,
    sleep: Callable[[float], None],
    dataset_cap: int | None = None,
    resize: ResizeSpec | None = None,
    min_free_bytes: int = 0,
    shard_resolver: ShardResolver | None = None,
    stream_max_missing: float | None = None,
    probe: Callable[[], bool] | None = None,
) -> dict[str, Any]:
    t0 = time.monotonic()
    counter = WireCounter(max_bytes, StatusLog(out, source).wire_bytes())
    run = _Run(
        source,
        out,
        counter,
        CountingHttp(counter, http_module),
        dataset_cap,
        resize,
        min_free_bytes,
    )
    run.probe = probe
    todo = [r for r in rows if not run.log.done(r, out)]
    start_used = counter.used
    stop: tuple[str, str] | None = None  # (status, reason) applied to every row left over
    streamed = False  # a zip_stream request was made (spacing)
    zip_read = False  # an archive was actually read (stop rule)
    flush = ledger_flush(run.log, counter)
    flush.__enter__()
    try:
        if installer is not None:
            installer(source)
        if shard_resolver is not None and any(r.kind == "tar_stream" for r in todo):
            while True:
                try:
                    run.shards = shard_resolver(source, run.http)
                    break
                except Exception as exc:
                    if not is_network_down(exc):
                        raise
                    run.wait_online(sleep)
        for kind, url, group in _groups(todo):
            if stop or run.aborted:
                break
            pending = [r for r in group if not run.log.done(r, out)]
            first_stream = kind == "zip_stream" and bool(pending) and not zip_read
            if kind == "zip_stream" and pending and not (url and run.log.known_missing_zip(url)):
                if streamed:
                    sleep(MIN_STREAM_INTERVAL_S)  # one archive at a time, >= 1 s apart
                streamed = True
            try:
                check_free(out, min_free_bytes)
                _with_backoff(run, kind, url, pending, sleep)
                read = [r for r in pending if run.log.rows[r.key]["status"] != EXCLUDED]
                if first_stream and read:  # the rule only judges an archive that was read
                    zip_read = True
                if first_stream and read and stream_max_missing is not None:
                    missing = sum(run.log.rows[r.key]["status"] == NOT_IN_ZIP for r in read)
                    if missing / len(read) > stream_max_missing:
                        stop = (
                            FAILED,
                            "stream_basename_assumption_failed: "
                            f"{missing}/{len(read)} rows not_in_zip in the first archive "
                            f"(> {stream_max_missing:.0%}); source stopped",
                        )
            except DiskLow as exc:
                stop = (DISK_LOW, str(exc))
            except CapReached as exc:
                stop = (CAP, str(exc))
            except HarvestRefused as exc:
                stop = (FAILED, f"harvest_refused: {_reason(exc)}")
            except NetworkDownTimeout as exc:
                stop = (FAILED, f"network_down: {exc}")  # resumable: retried by the next run
            except (
                PolicyMissing,
                RemoteZipError,
                ZipStreamError,
                urllib.error.URLError,
                tarfile.TarError,
                OSError,
                RuntimeError,
            ) as exc:
                for r in pending:
                    if r.key not in run.log.session:
                        run.fail(r, _reason(exc))
                run.unit_failed()
    except (HarvestRefused, PolicyMissing) as exc:  # installer: nothing may be requested
        stop = (FAILED, f"harvest_blocked: {_reason(exc)}")
    except NetworkDownTimeout as exc:
        stop = (FAILED, f"network_down: {exc}")
    finally:
        flush.__exit__(None, None, None)
    for r in [r for r in todo if r.key not in run.log.session]:
        if stop:
            run.log.add(r, stop[0], reason=stop[1])
        else:
            run.log.add(r, FAILED, reason=run.aborted or "not_processed")
    run.log.save_ledger(counter.used)
    status = [run.log.rows[r.key]["status"] for r in rows]
    return {
        "source_id": source,
        "requested": sum(s not in (NOT_IN_SHARD, NOT_IN_ZIP, EXCLUDED) for s in status),
        "fetched": status.count(FETCHED),
        "failed": status.count(FAILED),
        "cap_reached": status.count(CAP),
        "disk_low": status.count(DISK_LOW),
        "not_in_shard": status.count(NOT_IN_SHARD),
        "not_in_zip": status.count(NOT_IN_ZIP),
        "excluded": status.count(EXCLUDED),
        "wire_bytes": counter.used,
        "wire_bytes_this_run": counter.used - start_used,
        "cap": counter.cap,
        "seconds": round(time.monotonic() - t0, 1),
    }


def _merge_rank(rec: dict[str, Any]) -> int:
    """Status precedence when one row has records in several logs: a fetched image wins over
    everything, a recorded 'no allfiles.zip' (the zip route's dead end) loses to any other."""
    if rec["status"] == FETCHED:
        return 3
    reason = str(rec["excluded_reason"])
    return 1 if reason == NO_ZIP_REASON or reason.startswith(_HTTP_404) else 2


def merge_status(out: Path) -> int:
    """(Re)write ``fetch-status.parquet`` from every ``fetch-status-*.jsonl``; returns the rows."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    best: dict[tuple[str, str, str], tuple[int, dict[str, Any]]] = {}
    for p in sorted(out.glob("fetch-status-*.jsonl")):
        for rec in StatusLog(out, p.stem.removeprefix("fetch-status-")).rows.values():
            k = (rec["source_id"], rec["item_id"], rec["member"])
            rank = _merge_rank(rec)
            if k not in best or rank >= best[k][0]:  # a tie goes to the later file
                best[k] = (rank, rec)
    recs = [rec for _, rec in best.values()]
    recs.sort(key=lambda r: (r["source_id"], r["item_id"], r["member"]))
    fields = ["source_id", "item_id", "member", "url", "status", "excluded_reason"]
    fields += ["image_sha256", "bytes", "path"]
    resized = ["orig_sha256", "orig_bytes", "orig_width", "orig_height", "width", "height"]
    cols = {f: [r[f] for r in recs] for f in fields}
    for f in resized:  # null for rows fetched without --max-side
        cols[f] = [r.get(f) for r in recs]
    table = pa.table(cols) if recs else pa.table({})
    pq.write_table(table, out / "fetch-status.parquet")
    return len(recs)


def rows_from_table(path: Path, sources: Sequence[str] | None = None) -> list[FetchRow]:
    import pyarrow.parquet as pq

    cols = pq.read_table(path).to_pylist()
    want = set(sources or [])
    rows = [
        FetchRow(*(str(c[k] or "") for k in ("source_id", "item_id", "url", "member", "kind")))
        for c in cols
        if not want or c["source_id"] in want
    ]
    # r13 tables wrote url-less NCRMP rows as tar_member; there is no shard url to stream
    rows = [
        replace(r, kind="tar_stream") if r.kind == "tar_member" and not r.url else r for r in rows
    ]
    seen: set[tuple[str, str]] = set()
    for r in rows:  # r6: a basename item_id collides across folders and corrupts the join
        if (r.source_id, r.item_id) in seen:
            raise ValueError(f"{r.source_id}: duplicate item_id {r.item_id!r} in {path}")
        seen.add((r.source_id, r.item_id))
    return rows


def rekey_item_ids_to_member(out: Path, source: str) -> int:
    """Rewrite a source's status log so ``item_id`` is the ``member`` path (r6/r7: sweet-corals
    rows were keyed by basename before ids became member paths). Returns the rows changed;
    raises if the member paths are not unique. Idempotent."""
    path = out / f"fetch-status-{source}.jsonl"
    recs = [json.loads(x) for x in path.read_text().splitlines() if x.strip()]
    members = [r["member"] for r in recs]
    if len(set(members)) != len(members):
        raise ValueError(f"{source}: member paths are not unique, cannot key by member")
    changed = sum(r["item_id"] != r["member"] for r in recs)
    new = [{**r, "item_id": r["member"]} for r in recs]
    path.write_text("".join(json.dumps(r, sort_keys=True) + "\n" for r in new))
    return changed


__all__ = [
    "FetchRow",
    "fetch_source",
    "merge_status",
    "rekey_item_ids_to_member",
    "rows_from_table",
    "store_image",
]
