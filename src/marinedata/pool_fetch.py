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
import json
import os
import re
import tarfile
import time
import urllib.error
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .adapters import _http
from .adapters.remote_zip import RemoteZip, RemoteZipError
from .harvest.policy import HarvestRefused, PolicyMissing
from .pool_fetch_guard import MAX_ROW_RETRIES, HostLocks, backoff_delay, host_of, is_throttle
from .pool_fetch_io import CapReached, CountingHttp, WireCounter
from .pool_fetch_resize import (
    DECODE_FAILED,
    DISK_LOW,
    DecodeFailed,
    DiskLow,
    ResizeSpec,
    check_free,
    resize_image,
)
from .pool_fetch_zipstream import StreamedMember, ZipStreamError, stream_members

FETCHED, FAILED, CAP, NOT_IN_SHARD = "fetched", "fetch_failed", "cap_reached", "not_in_shard"
NOT_IN_ZIP = "not_in_zip"
KINDS = ("file", "zip_member", "tar_member", "zip_stream")
MIN_STREAM_INTERVAL_S = 1.0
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
        return bool(
            rec and rec["status"] in (FETCHED, NOT_IN_SHARD, NOT_IN_ZIP) and _present(rec, out)
        )

    def add(self, row: FetchRow, status: str, **extra: Any) -> dict[str, Any]:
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
        self.rows[row.key] = rec
        self.session.add(row.key)
        with self.path.open("a") as fh:
            fh.write(json.dumps(rec, sort_keys=True) + "\n")
        return rec


def _present(rec: dict[str, Any], out: Path) -> bool:
    return rec["status"] in (NOT_IN_SHARD, NOT_IN_ZIP) or bool(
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

    def fail(self, row: FetchRow, why: str) -> None:
        self.log.add(row, FAILED, reason=why)

    def unit_failed(self) -> None:
        """A whole file / zip / shard failed; many in a row means the host is the problem."""
        self.failures += 1
        if self.failures >= MAX_CONSECUTIVE_FAILURES:
            self.aborted = f"aborted after {MAX_CONSECUTIVE_FAILURES} consecutive failed units"

    def fetch_file(self, row: FetchRow) -> None:
        with self.http.open_url(row.url) as resp:
            self.ok(row, _read_all(resp))

    def fetch_zip(self, url: str, rows: Sequence[FetchRow]) -> None:
        names = {r.member.split("#", 1)[-1]: r for r in rows}
        rz = RemoteZip(url, self.http).open()
        present = {m.name: m for m in rz.members()}
        want = []
        for n, r in names.items():
            m = present.get(n)
            if m is None:
                self.fail(r, "member_not_in_zip")
            elif m.flags & 0x1 or m.method not in (0, 8):
                self.fail(r, f"unsupported_zip_member: method {m.method}, flags {m.flags:#x}")
            else:
                want.append(n)
        for i in range(0, len(want), ZIP_BATCH):
            for name, data in rz.read_members(want[i : i + ZIP_BATCH]):
                self.ok(names[name], data)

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

        try:
            with self.http.open_url(url) as resp:
                body = _CappedBody(resp, self.counter, self.dataset_cap)
                for m in stream_members(body, lambda n: resolve(n) is not None, MAX_MEMBER):
                    record(m)
                    if len(seen) == len(wanted):
                        break  # everything wanted is in: close the connection, skip the rest
        except _DatasetCap as exc:
            for key, r in wanted.items():
                if key not in seen:
                    self.log.add(r, CAP, reason=f"dataset_cap: {exc}")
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


def _with_backoff(
    run: _Run, kind: str, url: str | None, pending: list[FetchRow], sleep: Callable[[float], None]
) -> None:
    """Run one unit; a 503/429 is retried (Retry-After / exponential, 5 min cap), 3 times max."""
    for attempt in range(MAX_ROW_RETRIES + 1):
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
            else:
                run.fetch_tar(str(url), todo)
            return
        except Exception as exc:
            if attempt >= MAX_ROW_RETRIES or not is_throttle(exc):
                raise
            sleep(backoff_delay(attempt, exc))


def _groups(rows: Sequence[FetchRow]) -> list[tuple[str, str | None, list[FetchRow]]]:
    """Work units in input order: one per file row, one per zip / tar url."""
    units: list[tuple[str, str | None, list[FetchRow]]] = []
    index: dict[tuple[str, str], list[FetchRow]] = {}
    for r in rows:
        if r.kind not in KINDS:
            raise ValueError(f"{r.source_id}/{r.item_id}: kind {r.kind!r} not in {KINDS}")
        if r.kind == "file":
            units.append(("file", None, [r]))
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
    http_module: Any = _http,
    sleep: Callable[[float], None] = time.sleep,
) -> dict[str, Any]:
    """Fetch ``rows`` of one source under a byte cap that counts across re-runs of ``out``.

    One process per download host: a lock per host under ``out/.locks`` is taken before any
    request and ``HostLocked`` is raised if another process holds it.
    """
    out.mkdir(parents=True, exist_ok=True)
    rows = list(rows)
    with HostLocks(out, {host_of(r.url) for r in rows}):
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
    todo = [r for r in rows if not run.log.done(r, out)]
    start_used = counter.used
    stop: tuple[str, str] | None = None  # (status, reason) applied to every row left over
    streamed = False
    try:
        if installer is not None:
            installer(source)
        for kind, url, group in _groups(todo):
            if stop or run.aborted:
                break
            pending = [r for r in group if not run.log.done(r, out)]
            if kind == "zip_stream" and pending:
                if streamed:
                    sleep(MIN_STREAM_INTERVAL_S)  # one archive at a time, >= 1 s apart
                streamed = True
            try:
                check_free(out, min_free_bytes)
                _with_backoff(run, kind, url, pending, sleep)
            except DiskLow as exc:
                stop = (DISK_LOW, str(exc))
            except CapReached as exc:
                stop = (CAP, str(exc))
            except HarvestRefused as exc:
                stop = (FAILED, f"harvest_refused: {_reason(exc)}")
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
    for r in [r for r in todo if r.key not in run.log.session]:
        if stop:
            run.log.add(r, stop[0], reason=stop[1])
        else:
            run.log.add(r, FAILED, reason=run.aborted or "not_processed")
    run.log.save_ledger(counter.used)
    status = [run.log.rows[r.key]["status"] for r in rows]
    return {
        "source_id": source,
        "requested": sum(s not in (NOT_IN_SHARD, NOT_IN_ZIP) for s in status),
        "fetched": status.count(FETCHED),
        "failed": status.count(FAILED),
        "cap_reached": status.count(CAP),
        "disk_low": status.count(DISK_LOW),
        "not_in_shard": status.count(NOT_IN_SHARD),
        "not_in_zip": status.count(NOT_IN_ZIP),
        "wire_bytes": counter.used,
        "wire_bytes_this_run": counter.used - start_used,
        "cap": counter.cap,
        "seconds": round(time.monotonic() - t0, 1),
    }


def merge_status(out: Path) -> int:
    """(Re)write ``fetch-status.parquet`` from every ``fetch-status-*.jsonl``; returns the rows."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    recs: list[dict[str, Any]] = []
    for p in sorted(out.glob("fetch-status-*.jsonl")):
        recs += list(StatusLog(out, p.stem.removeprefix("fetch-status-")).rows.values())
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
