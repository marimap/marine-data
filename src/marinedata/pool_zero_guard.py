"""Zero-fetch guard for ``scripts/pool_build_c.sh``: which sources fetched nothing, and why.

A source with no ``fetched`` row is EXCLUDED (reported, build goes on) only when every one of
its rows has the status ``excluded`` (a recorded reason, e.g. ``pangaea_no_allfiles_zip``) and
every selected row is accounted for. Anything else (a row with another status, or selected rows
that never got a status: the source never ran or crashed) is a HALT."""

from __future__ import annotations

from collections import Counter
from collections.abc import Mapping, Sequence
from typing import Any

EXCLUDED = "excluded"


def zero_fetch_verdict(
    status: Sequence[Mapping[str, Any]], selected_rows: Mapping[str, int] | None = None
) -> dict[str, Any]:
    """``{"fetched": {src: n}, "excluded": {src: {reason: n}}, "halt": {src: why}}``."""
    selected_rows = dict(selected_rows or {})
    by_src: dict[str, list[Mapping[str, Any]]] = {}
    for r in status:
        by_src.setdefault(r["source_id"], []).append(r)
    for sid in selected_rows:
        by_src.setdefault(sid, [])
    fetched: dict[str, int] = {}
    excluded: dict[str, dict[str, int]] = {}
    halt: dict[str, str] = {}
    for sid in sorted(by_src):
        rows = by_src[sid]
        n = sum(r["status"] == "fetched" for r in rows)
        fetched[sid] = n
        if n:
            continue
        other = Counter(r["status"] for r in rows if r["status"] != EXCLUDED)
        if not rows:
            halt[sid] = "no fetch status at all (never ran)"
        elif other:
            halt[sid] = f"nothing fetched and statuses {dict(sorted(other.items()))}"
        elif selected_rows.get(sid, len(rows)) > len(rows):
            halt[sid] = f"{selected_rows[sid] - len(rows)} selected rows have no fetch status"
        else:
            excluded[sid] = dict(sorted(Counter(r["excluded_reason"] for r in rows).items()))
    return {"fetched": fetched, "excluded": excluded, "halt": halt}
