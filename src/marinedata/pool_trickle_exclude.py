"""Plan-C build, PANGAEA trickle running (r22): the build starts no PANGAEA fetch (D11: one PANGAEA
process), so every selected PANGAEA row it did not fetch is recorded ``excluded`` with the reason
``pangaea_trickle`` and counted -- not a halt. The trickle's own images go to a later release.

    python -I -m marinedata.pool_trickle_exclude <build dir>

Writes ``fetch-status-pangaea-roelfsema-pool-trickle.jsonl`` (sorts after the build's logs, so it
wins ties in :func:`~marinedata.pool_fetch.merge_status`; a fetched image still wins over it) and
``pangaea-trickle-excluded.json``. Idempotent. No ledger is written, no network is used.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

from .pool_fetch import EXCLUDED, FETCHED, FetchRow, StatusLog, rows_from_table
from .pool_fetch_perimage import perimage_name

SOURCE = "pangaea-roelfsema-pool"
TRICKLE_LOG = f"{SOURCE}-trickle"
REASON = "pangaea_trickle"


def exclude_for_trickle(build: Path, rows: list[FetchRow], source: str = SOURCE) -> dict[str, int]:
    """Record ``pangaea_trickle`` for every row of ``source`` with no fetched image in the build."""
    logs = [StatusLog(build, source), StatusLog(build, perimage_name(source))]
    mine = StatusLog(build, f"{source}-trickle")
    counts = {"selected": 0, "fetched_by_build": 0, "pangaea_trickle": 0}
    for row in rows:
        if row.source_id != source:
            continue
        counts["selected"] += 1
        if any(log.done(row, build) and log.rows[row.key]["status"] == FETCHED for log in logs):
            counts["fetched_by_build"] += 1
            continue
        rec = mine.rows.get(row.key)
        if rec is None or rec["excluded_reason"] != REASON:
            mine.add(row, EXCLUDED, reason=REASON)
        counts["pangaea_trickle"] += 1
    return counts


def main(argv: list[str]) -> int:
    build = Path(argv[0])
    rows = rows_from_table(build / "selection" / "fetch-rows.parquet", [SOURCE])
    counts = exclude_for_trickle(build, rows)
    (build / "pangaea-trickle-excluded.json").write_text(json.dumps(counts, sort_keys=True) + "\n")
    print(json.dumps(counts, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
