"""Paced per-image PANGAEA fetch for datasets that have no ``allfiles.zip`` (r17).

The 26 child datasets of 877578 (877551-877576) have no archive (404), so every image is one
request to its own ``hs.pangaea.de`` url, one at a time:

* order: seeded round-robin across the datasets, so a cut at any point still covers every site;
* pacing: >= ``MIN_INTERVAL_S`` between requests; Retry-After honoured; a 503/429 backs off
  exponentially (10, 20, 40 ... s, capped at 10 min) -- except that a ``Retry-After`` <= 60 s is
  waited exactly (never under 1 s, no growth); after ``PAUSE_AFTER`` consecutive throttles AND no
  success for 60 min the run pauses 30 min and resumes;
* deadline: a callable; once it is true the run stops cleanly and every row not yet fetched is
  ``excluded`` / ``pangaea_deadline`` (resumable: a later run fetches them);
* status goes to its OWN log (``fetch-status-<source>-perimage.jsonl`` + ledger), never to the
  files of a zip-route process; ``merge_status`` lets a later ``fetched`` supersede the old
  ``pangaea_no_allfiles_zip``.
Raw bytes stay in memory; only the resized JPEG is stored (``resize``).
"""

from __future__ import annotations

import json
import os
import random
import subprocess
import time
import urllib.error
from collections import defaultdict
from collections.abc import Callable, Iterable, Sequence
from dataclasses import asdict
from pathlib import Path
from typing import Any

from .adapters import _http
from .harvest.policy import HarvestRefused, PolicyMissing
from .pool_fetch import (
    CAP,
    DEADLINE_REASON,
    EXCLUDED,
    FAILED,
    MAX_CONSECUTIVE_FAILURES,
    FetchRow,
    Installer,
    StatusLog,
    _reason,
    _Run,
)
from .pool_fetch_guard import HostLocks, is_throttle, retry_after_of
from .pool_fetch_io import CapReached, CountingHttp, WireCounter
from .pool_fetch_ledger import ledger_flush
from .pool_fetch_net import NetworkDownTimeout, is_network_down, tcp_probe, wait_for_connectivity
from .pool_fetch_resize import DISK_LOW, DiskLow, ResizeSpec, check_free
from .pool_fetch_window import REVISIT_AFTER_S, run_window

MIN_INTERVAL_S = 1.0
BACKOFF_BASE_S = 10.0
BACKOFF_CAP_S = 600.0
RETRY_AFTER_MAX_S = 60.0  # a Retry-After up to this is obeyed exactly (no growth)
PAUSE_AFTER = 20  # consecutive throttled requests ...
PAUSE_NO_SUCCESS_S = 3600.0  # ... AND no success for this long -> pause
PAUSE_S = 1800.0
ROW_THROTTLE_TRIES = 6  # one row is parked (fetch_failed, resumable) after this many
SLEEP_CHUNK_S = 60.0
LOCK_HOSTS = ("hs.pangaea.de", "download.pangaea.de")  # D11: one PANGAEA process at a time


def perimage_name(source: str) -> str:
    return f"{source}-perimage"


def backoff(attempt: int, exc: BaseException) -> float:
    """Retry-After <= 60 s: wait exactly that (>= 1 s), no growth. Otherwise exponential, capped."""
    asked = retry_after_of(exc)
    if asked is not None and asked <= RETRY_AFTER_MAX_S:
        return max(asked, MIN_INTERVAL_S)
    return float(min(asked if asked is not None else BACKOFF_BASE_S * 2**attempt, BACKOFF_CAP_S))


class _OneShot:
    """``http`` module proxy: one attempt per call (``slow_retries=1``), so a 503 and its
    Retry-After reach the pacing loop here instead of ``open_url``'s own 2..120 s backoff."""

    def __init__(self, inner: Any) -> None:
        self._inner = inner

    def __getattr__(self, name: str) -> Any:
        return getattr(self._inner, name)

    def open_url(self, url: str, **kw: Any) -> Any:
        return self._inner.open_url(url, slow_retries=1, **kw)


def perimage_rows(
    selection: Iterable[FetchRow],
    image_urls: dict[str, str],
    datasets: Iterable[str],
    seed: int = 0,
) -> list[FetchRow]:
    """Per-image ``file`` rows for the rows of ``datasets`` (item_id ``<dataset>/<name>``),
    seeded round-robin across datasets. A row without an image url raises (no silent drop)."""
    want = set(datasets)
    by_ds: dict[str, list[FetchRow]] = defaultdict(list)
    for r in selection:
        ds = r.item_id.split("/", 1)[0]
        if ds in want:
            by_ds[ds].append(r)
    missing = [r.item_id for rs in by_ds.values() for r in rs if r.item_id not in image_urls]
    if missing:
        raise ValueError(f"{len(missing)} rows have no image url in the metadata: {missing[:3]}")
    rng = random.Random(seed)
    lanes = []
    for ds in sorted(by_ds):
        rs = sorted(by_ds[ds], key=lambda r: r.item_id)
        rng.shuffle(rs)
        lanes.append(
            [FetchRow(r.source_id, r.item_id, image_urls[r.item_id], r.member, "file") for r in rs]
        )
    out: list[FetchRow] = []
    for i in range(max((len(x) for x in lanes), default=0)):
        out += [lane[i] for lane in lanes if i < len(lane)]
    return out


def _alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
        cmd = subprocess.run(
            ["ps", "-o", "command=", "-p", str(pid)], capture_output=True, text=True, check=False
        ).stdout
    except OSError:
        return False
    return "pool fetch" in cmd


class PidDeadline:
    """True once every OTHER fetch listed in ``pids_file`` has exited, plus ``grace_s``. The moment
    they all exited is persisted in ``state`` so a restart keeps the same deadline."""

    def __init__(
        self,
        pids_file: Path,
        state: Path,
        grace_s: float,
        exclude_host: str = "download.pangaea.de",
        clock: Callable[[], float] = time.time,
        alive: Callable[[int], bool] = _alive,
    ) -> None:
        self.pids_file, self.state, self.grace_s = pids_file, state, grace_s
        self.exclude_host, self.clock, self.alive = exclude_host, clock, alive

    def _others_alive(self) -> bool | None:
        if not self.pids_file.is_file():
            return None  # cannot judge: not a deadline
        for line in self.pids_file.read_text().splitlines():
            parts = line.split()
            other = len(parts) >= 2 and parts[0].isdigit() and parts[1] != self.exclude_host
            if other and self.alive(int(parts[0])):
                return True
        return False

    def exited_at(self) -> float | None:
        if self.state.is_file():
            return float(json.loads(self.state.read_text())["all_exited_at"])
        if self._others_alive() is False:
            now = self.clock()
            self.state.write_text(json.dumps({"all_exited_at": now}) + "\n")
            return now
        return None

    def __call__(self) -> bool:
        t = self.exited_at()
        return t is not None and self.clock() >= t + self.grace_s


def _pause(seconds: float, sleep: Callable[[float], None], deadline: Callable[[], bool]) -> None:
    left = seconds
    while left > 0 and not deadline():
        step = min(SLEEP_CHUNK_S, left)
        sleep(step)
        left -= step


def fetch_perimage(
    source: str,
    rows: Sequence[FetchRow],
    out: Path,
    max_bytes: int,
    *,
    installer: Installer | None = None,
    resize: ResizeSpec | None = None,
    min_free_bytes: int = 0,
    deadline: Callable[[], bool] = lambda: False,
    http_module: Any = _http,
    sleep: Callable[[float], None] = time.sleep,
    clock: Callable[[], float] = time.monotonic,
    recall_window: int = 0,
    revisit_after: float = REVISIT_AFTER_S,
    cap_fn: Callable[[], int] | None = None,
    probe: Callable[[], bool] | None = None,
) -> dict[str, Any]:
    out.mkdir(parents=True, exist_ok=True)
    rows = list(rows)
    with HostLocks(out, LOCK_HOSTS):
        return _run(
            source,
            rows,
            out,
            max_bytes,
            installer,
            resize,
            min_free_bytes,
            deadline,
            http_module,
            sleep,
            clock,
            recall_window,
            revisit_after,
            cap_fn,
            probe,
        )


def _run(
    source,
    rows,
    out,
    max_bytes,
    installer,
    resize,
    min_free_bytes,
    deadline,  # type: ignore[no-untyped-def]
    http_module,
    sleep,
    clock,
    recall_window=0,
    revisit_after=REVISIT_AFTER_S,
    cap_fn=None,
    probe=None,
) -> dict[str, Any]:
    t0 = clock()
    log = StatusLog(out, perimage_name(source))
    counter = WireCounter(max_bytes, log.wire_bytes(), cap_fn=cap_fn)
    run = _Run(
        source,
        out,
        counter,
        CountingHttp(counter, _OneShot(http_module)),
        None,
        resize,
        min_free_bytes,
    )
    run.log = log
    todo = [r for r in rows if not log.done(r, out)]
    start_used = counter.used
    stop: tuple[str, str] | None = None
    hit_deadline = False
    consecutive = 0  # consecutive throttled requests
    last_ok = clock()  # last success (run start counts: the 60 min window starts here)
    last = None
    wstats = None
    flush = ledger_flush(log, counter)
    flush.__enter__()
    try:
        if installer is not None:
            installer(source)
        if recall_window > 0:
            stop, hit_deadline, wstats = run_window(
                todo,
                run,
                recall_window,
                out=out,
                min_free_bytes=min_free_bytes,
                deadline=deadline,
                sleep=sleep,
                clock=clock,
                retry_after_of=retry_after_of,
                revisit_after=revisit_after,
            )
        for row in [] if recall_window > 0 else todo:
            if stop or run.aborted:
                break
            tries = 0
            while True:
                if deadline():
                    hit_deadline = True
                    break
                if last is not None and clock() - last < MIN_INTERVAL_S:
                    sleep(MIN_INTERVAL_S - (clock() - last))
                last = clock()
                try:
                    check_free(out, min_free_bytes)
                    run.fetch_file(row)
                    consecutive = 0
                    last_ok = clock()
                    break
                except DiskLow as exc:
                    stop = (DISK_LOW, str(exc))
                except CapReached as exc:
                    stop = (CAP, str(exc))
                except HarvestRefused as exc:
                    stop = (FAILED, f"harvest_refused: {_reason(exc)}")
                except (PolicyMissing, urllib.error.URLError, OSError, RuntimeError) as exc:
                    if is_network_down(exc):  # offline, not a failed unit: wait, ask again
                        try:
                            wait_for_connectivity(
                                lambda: deadline() or (probe or tcp_probe)(), sleep
                            )
                        except NetworkDownTimeout as down:
                            stop = (FAILED, f"network_down: {down}")
                            break
                        continue
                    if not is_throttle(exc):
                        run.fail(row, _reason(exc))
                        consecutive = 0
                        run.unit_failed()
                        break
                    consecutive += 1
                    tries += 1
                    if tries >= ROW_THROTTLE_TRIES:
                        run.fail(row, f"throttled_{tries}x: {_reason(exc)}")
                        break
                    if consecutive >= PAUSE_AFTER and clock() - last_ok >= PAUSE_NO_SUCCESS_S:
                        _pause(PAUSE_S, sleep, deadline)
                        consecutive = 0
                    else:
                        _pause(backoff(tries - 1, exc), sleep, deadline)
                    continue
                break
            if hit_deadline:
                break
    except (HarvestRefused, PolicyMissing) as exc:
        stop = (FAILED, f"harvest_blocked: {_reason(exc)}")
    finally:
        flush.__exit__(None, None, None)
    for r in [r for r in todo if r.key not in run.log.session]:
        if stop:
            run.log.add(r, stop[0], reason=stop[1])
        elif hit_deadline:
            run.log.add(r, EXCLUDED, reason=DEADLINE_REASON)
        else:
            run.log.add(r, FAILED, reason=run.aborted or MAX_FAIL_REASON)
    run.log.save_ledger(counter.used)
    status = [run.log.rows[r.key] for r in rows]
    count = lambda s: sum(x["status"] == s for x in status)  # noqa: E731
    extra = {}
    if wstats is not None:
        extra = {"window": asdict(wstats), "pangaea_unavailable": wstats.unavailable}
    return {
        **extra,
        "source_id": source,
        "requested": len(rows),
        "fetched": count("fetched"),
        "failed": count(FAILED),
        "cap_reached": count(CAP),
        "disk_low": count(DISK_LOW),
        "pangaea_deadline": sum(x["excluded_reason"] == DEADLINE_REASON for x in status),
        "excluded": count(EXCLUDED),
        "wire_bytes": counter.used,
        "wire_bytes_this_run": counter.used - start_used,
        "cap": counter.cap,
        "seconds": round(clock() - t0, 1),
    }


MAX_FAIL_REASON = f"aborted after {MAX_CONSECUTIVE_FAILURES} consecutive failed units"

__all__ = ["PidDeadline", "fetch_perimage", "perimage_name", "perimage_rows"]
