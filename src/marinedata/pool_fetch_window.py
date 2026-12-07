"""Recall window for the paced PANGAEA per-image fetch (r19, r20).

A 503 from ``hs.pangaea.de`` is a "Please wait..." page with Retry-After 2-7 s: the file looks
to be staged and comes online later. Instead of retrying the same file, a 503'd row goes to a
revisit queue (eligible after ``max(Retry-After, revisit_after)``, default 600 s) and the next
row is asked for, with at most ``window`` rows waiting. Pacing is global: >= ``MIN_INTERVAL_S``
between any two requests, and a Retry-After pauses every request for that long. A row still
503 ``GIVE_UP_S`` after its first 503 is ``excluded`` / ``pangaea_unavailable`` (resumable) and
its slot is freed.
"""

from __future__ import annotations

import urllib.error
from collections import deque
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any

from .harvest.policy import HarvestRefused, PolicyMissing
from .pool_fetch import CAP, EXCLUDED, FAILED, UNAVAILABLE_REASON, FetchRow, _reason
from .pool_fetch_guard import is_throttle
from .pool_fetch_io import CapReached
from .pool_fetch_resize import DISK_LOW, DiskLow, check_free

MIN_INTERVAL_S = 1.0
REVISIT_AFTER_S = 600.0  # r20: a parked file needs ~8 min to be staged (r19 median 485 s)
GIVE_UP_S = 1800.0
RETRY_AFTER_MAX_S = 60.0
BACKOFF_BASE_S = 10.0
BACKOFF_CAP_S = 600.0
PAUSE_AFTER = 20
PAUSE_NO_SUCCESS_S = 3600.0
PAUSE_S = 1800.0
SLEEP_CHUNK_S = 60.0


@dataclass
class _Wait:
    row: FetchRow
    first: float
    eligible: float
    tries: int = 1


@dataclass
class WindowStats:
    requests: int = 0
    ok: int = 0
    throttled: int = 0
    other_errors: int = 0
    unavailable: int = 0
    revisit_seconds: list[float] = field(default_factory=list)


def run_window(
    todo: Sequence[FetchRow],
    run: Any,
    window: int,
    *,
    out: Any,
    min_free_bytes: int,
    deadline: Callable[[], bool],
    sleep: Callable[[float], None],
    clock: Callable[[], float],
    retry_after_of: Callable[[BaseException], float | None],
    revisit_after: float = REVISIT_AFTER_S,
) -> tuple[tuple[str, str] | None, bool, WindowStats]:
    """-> (stop, hit_deadline, stats). Rows neither fetched nor failed are left for the caller."""
    stats = WindowStats()
    fresh = deque(todo)
    waiting: dict[str, _Wait] = {}
    stop: tuple[str, str] | None = None
    last: float | None = None
    resume_at = 0.0  # a Retry-After pauses every request until here
    consecutive = 0
    last_ok = clock()

    def pause(seconds: float) -> None:
        left = seconds
        while left > 0 and not deadline():
            step = min(SLEEP_CHUNK_S, left)
            sleep(step)
            left -= step

    while not stop and not run.aborted:
        if deadline():
            return stop, True, stats
        now = clock()
        for key, w in list(waiting.items()):
            if now - w.first >= GIVE_UP_S:
                run.log.add(w.row, EXCLUDED, reason=UNAVAILABLE_REASON)
                stats.unavailable += 1
                del waiting[key]
        ready = sorted((w for w in waiting.values() if w.eligible <= now), key=lambda w: w.first)
        if ready:
            row, w = ready[0].row, ready[0]
        elif fresh and len(waiting) < window:
            row, w = fresh.popleft(), None
        elif waiting:  # window full (or nothing fresh): wait for the earliest revisit
            pause(max(min(x.eligible for x in waiting.values()) - now, MIN_INTERVAL_S))
            continue
        else:
            break
        gap = max(resume_at - now, (last + MIN_INTERVAL_S - now) if last is not None else 0.0)
        if gap > 0:
            sleep(gap)
        last = clock()
        stats.requests += 1
        try:
            check_free(out, min_free_bytes)
            run.fetch_file(row)
        except DiskLow as exc:
            stop = (DISK_LOW, str(exc))
        except CapReached as exc:
            stop = (CAP, str(exc))
        except HarvestRefused as exc:
            stop = (FAILED, f"harvest_refused: {_reason(exc)}")
        except (PolicyMissing, urllib.error.URLError, OSError, RuntimeError) as exc:
            if not is_throttle(exc):
                waiting.pop(row.key, None)
                stats.other_errors += 1
                run.fail(row, _reason(exc))
                consecutive = 0
                run.unit_failed()
                continue
            stats.throttled += 1
            consecutive += 1
            ask = retry_after_of(exc)
            tries = (w.tries + 1) if w else 1
            if ask is not None and ask <= RETRY_AFTER_MAX_S:
                gap_s = max(ask, MIN_INTERVAL_S)
            else:
                grown = ask if ask is not None else BACKOFF_BASE_S * 2 ** (tries - 1)
                gap_s = float(min(grown, BACKOFF_CAP_S))
            if consecutive >= PAUSE_AFTER and last - last_ok >= PAUSE_NO_SUCCESS_S:
                gap_s, consecutive = PAUSE_S, 0
            resume_at = last + gap_s
            first = w.first if w else last
            waiting[row.key] = _Wait(row, first, last + max(ask or 0.0, revisit_after), tries)
        else:
            stats.ok += 1
            consecutive = 0
            last_ok = clock()
            if w is not None:
                stats.revisit_seconds.append(last_ok - w.first)
                del waiting[row.key]
    return stop, False, stats
