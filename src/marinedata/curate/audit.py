"""``curate audit``: seeded TSV sample sheet (N selected + N per exclusion reason)."""

from __future__ import annotations

import csv
import hashlib
from pathlib import Path
from typing import Any

import pyarrow.parquet as pq

COLUMNS = (
    "group",
    "item_id",
    "source_id",
    "region",
    "session",
    "relative_path",
    "excluded_reason",
    "verdict",
)


def _rank(seed: int, item_id: str) -> str:
    return hashlib.sha256(f"{seed}:{item_id}".encode()).hexdigest()


def sample_rows(rows: list[dict[str, Any]], n: int, seed: int) -> list[dict[str, Any]]:
    """N selected + N per distinct exclusion reason, seeded, sorted by (group, rank)."""
    groups: dict[str, list[dict[str, Any]]] = {}
    for r in rows:
        groups.setdefault("selected" if r["selected"] else str(r["excluded_reason"]), []).append(r)
    out: list[dict[str, Any]] = []
    for name in sorted(groups):
        picked = sorted(groups[name], key=lambda r: _rank(seed, str(r["item_id"])))[:n]
        out += [{**r, "group": name, "verdict": ""} for r in picked]
    return out


def write_audit(selection: Path, out: Path, n: int, seed: int) -> int:
    rows = pq.read_table(selection).to_pylist()
    sheet = sample_rows(rows, n, seed)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=COLUMNS, delimiter="\t", extrasaction="ignore")
        w.writeheader()
        for r in sheet:
            w.writerow({k: ("" if r.get(k) is None else r.get(k)) for k in COLUMNS})
    return len(sheet)
