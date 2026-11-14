"""Helpers of the post-build PANGAEA trickle (r21): a stop-file deadline, the selection of rows
the build did not fetch, and a read-only progress summary. No network."""

from __future__ import annotations

import json
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

from .pool_fetch import FETCHED, FetchRow, StatusLog
from .pool_fetch_perimage import perimage_name


def build_wire_bytes(build_out: Path) -> int:
    """Sum of ``wire_bytes`` over every ``fetch-ledger-*.json`` of the build (read-only)."""
    return sum(
        int(json.loads(p.read_text()).get("wire_bytes", 0))
        for p in sorted(build_out.glob("fetch-ledger-*.json"))
    )


def build_remaining_cap(build_out: Path, total_cap: int) -> int:
    """Wire cap of the trickle's OWN ledger: the total minus all build ledgers (r22: re-read
    hourly, because the build keeps spending while the trickle runs)."""
    return max(0, int(total_cap) - build_wire_bytes(build_out))


class StopFile:
    """Deadline callable: true once ``path`` exists (``touch STOP`` stops the run cleanly)."""

    def __init__(self, path: Path) -> None:
        self.path = path

    def __call__(self) -> bool:
        return self.path.exists()


def any_of(*checks: Callable[[], bool]) -> Callable[[], bool]:
    return lambda: any(c() for c in checks)


def rows_not_done_by_build(
    rows: Sequence[FetchRow], build_out: Path, source: str
) -> list[FetchRow]:
    """Rows the build's per-image log does not count as done (fetched with the file present, or
    a final exclusion). ``pangaea_deadline`` / ``pangaea_unavailable`` / never attempted stay."""
    log = StatusLog(build_out, perimage_name(source))
    return [r for r in rows if not log.done(r, build_out)]


def progress(rows: Sequence[FetchRow], out: Path, source: str, cap: int) -> dict[str, Any]:
    """Read-only summary of the trickle's own log: totals, wire used, last error."""
    log = StatusLog(out, perimage_name(source))
    recs = [log.rows.get(r.key) for r in rows]
    fetched = sum(
        bool(x and x["status"] == FETCHED and log.done(r, out))
        for x, r in zip(recs, rows, strict=True)
    )
    remaining = sum(not log.done(r, out) for r in rows)
    last = ""
    for rec in reversed(list(log.rows.values())):
        if rec["status"] != FETCHED and rec["excluded_reason"]:
            last = f"{rec['item_id']}: {rec['excluded_reason']}"[:200]
            break
    return {
        "total": len(rows),
        "fetched": fetched,
        "remaining": remaining,
        "wire_bytes": log.wire_bytes(),
        "cap": cap,
        "last_error": last,
    }


def dumps(d: dict[str, Any]) -> str:
    return json.dumps(d, sort_keys=True)
