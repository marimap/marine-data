"""Seeded C.5 audit sample over an assembled pool dir (fetched images only)."""

from __future__ import annotations

import hashlib
import math
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from ..gates.pool_caps import retained
from ..gates.pool_config import PoolConfig
from ..gates.pool_load import read_rows

KEPT, DROPPED = "kept", "dropped"
SHEET_COLUMNS = (
    "group",
    "item_id",
    "source_id",
    "region",
    "session",
    "relative_path",
    "excluded_reason",
    "verdict",
    "reviewer",
    "reviewed_at",
)
# Columns that would reveal kept vs dropped: never in review pages or reviewer exports.
SEALED_COLUMNS = ("group", "excluded_reason")
REVIEW_COLUMNS = tuple(c for c in SHEET_COLUMNS if c not in SEALED_COLUMNS)
VERDICTS = ("reef", "non-reef", "unsure")
# Dropped-reef (C.5) measures image-content filters only. dup/cap/fetch drops are not content
# judgements, and privacy_* drops (faces) are intentional whatever the image shows (r25).
CONTENT_DROP_PREFIXES = ("cascade:", "low_visibility")
PRIVACY_DROP_PREFIX = "privacy_"


def is_content_drop(excluded_reason: str) -> bool:
    return str(excluded_reason or "").startswith(CONTENT_DROP_PREFIXES)


def is_privacy_drop(excluded_reason: str) -> bool:
    return str(excluded_reason or "").startswith(PRIVACY_DROP_PREFIX)


def _rank(seed: int, item_id: str) -> str:
    return hashlib.sha256(f"{seed}:{item_id}".encode()).hexdigest()


def sample_size(n_kept: int, cfg: PoolConfig) -> int:
    """1 % of kept rows, clamped to [sample_min, sample_max], never above what exists."""
    want = min(
        max(math.ceil(cfg.audit_kept_share * n_kept), cfg.audit_sample_min), cfg.audit_sample_max
    )
    return min(want, n_kept)


def _has_image(pool_dir: Path, row: Mapping[str, Any]) -> bool:
    rel = row.get("image_path")
    return bool(rel) and (pool_dir / str(rel)).is_file()


def source_ids(rows: Sequence[Mapping[str, Any]]) -> list[str]:
    return sorted({str(r["source_id"]) for r in rows if r.get("source_id")})


def audit_sample(
    pool_dir: Path, rows: Sequence[Mapping[str, Any]], source: str, cfg: PoolConfig, seed: int
) -> list[dict[str, Any]]:
    """Sample for one source: kept rows then dropped rows, each ordered by seeded rank.

    Only rows whose image file exists in the pool dir qualify (a reviewer cannot judge a row
    that was never fetched). ``group`` is ``kept`` / ``dropped``;
    ``item_id`` is the image sha256."""
    mine = [r for r in rows if r.get("source_id") == source and _has_image(pool_dir, r)]
    kept = [r for r in mine if retained(r)]
    dropped = [r for r in mine if not retained(r)]

    def pick(group: str, pool: list[Mapping[str, Any]], n: int) -> list[dict[str, Any]]:
        ranked = sorted(pool, key=lambda r: _rank(seed, str(r["image_sha256"])))[:n]
        return [
            {
                "group": group,
                "item_id": str(r["image_sha256"]),
                "source_id": source,
                "region": r.get("region") or "",
                "session": r.get("split_group") or "",
                "relative_path": str(r["image_path"]),
                "excluded_reason": r.get("excluded_reason") or "",
                "verdict": "",
            }
            for r in ranked
        ]

    return pick(KEPT, kept, sample_size(len(kept), cfg)) + pick(
        DROPPED, dropped, min(cfg.audit_dropped_n, len(dropped))
    )


def load_pool_sample(
    pool_dir: Path, source: str, cfg: PoolConfig, seed: int
) -> tuple[list[dict[str, Any]], int]:
    """(sample, retained row count of the source) read from ``pool_dir``."""
    rows = read_rows(pool_dir)
    n_retained = sum(1 for r in rows if r.get("source_id") == source and retained(r))
    return audit_sample(pool_dir, rows, source, cfg, seed), n_retained
