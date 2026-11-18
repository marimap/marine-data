"""Source and region caps for the pretrain pool (D10), enforced by selection.

:func:`apply_caps` never drops a row: it returns a new selection in which excess rows carry
``excluded_reason: cap_source`` or ``cap_region``. Which rows go is a seeded hash of the image
sha256, so a rerun picks the same ones. The pool gate (P8) then checks the result."""

from __future__ import annotations

import hashlib
import math
from collections import Counter
from collections.abc import Collection, Mapping, Sequence
from typing import Any

from .pool_config import PoolConfig

CAP_SOURCE, CAP_REGION = "cap_source", "cap_region"
MAX_ROUNDS = 64


class PoolCapError(ValueError):
    """The caps cannot hold for this selection (too few sources or regions, or a null region)."""


def retained(row: Mapping[str, Any]) -> bool:
    return not str(row.get("excluded_reason") or "").strip()


def _rank(seed: int, row: Mapping[str, Any]) -> str:
    return hashlib.sha256(f"{seed}:{row['image_sha256']}".encode()).hexdigest()


def _trim(
    rows: list[dict[str, Any]],
    column: str,
    share: float,
    reason: str,
    seed: int,
    pinned: frozenset[str] = frozenset(),
) -> bool:
    """Trim every over-share value of ``column`` to its exact limit; True when anything moved.

    Rows whose image sha256 is in ``pinned`` are never trimmed: only the others of an over-share
    value go, down to the limit (or to none, when pinned rows alone fill it)."""
    live = [i for i, r in enumerate(rows) if retained(r)]
    total = len(live)
    counts = Counter(rows[i][column] for i in live)
    changed = False
    for value, n in sorted(counts.items(), key=lambda kv: (-kv[1], str(kv[0]))):
        others = total - n
        # keep k with k <= share * (k + others)  =>  k <= share * others / (1 - share)
        limit = n if share >= 1.0 else math.floor(share * others / (1 - share) + 1e-9)
        if n <= limit:
            continue
        same = [i for i in live if rows[i][column] == value]
        held = sum(1 for i in same if rows[i].get("image_sha256") in pinned)
        mine = sorted(
            (i for i in same if rows[i].get("image_sha256") not in pinned),
            key=lambda i: _rank(seed, rows[i]),
        )
        drop = mine[max(limit - held, 0) :]
        for i in drop:
            rows[i] = {**rows[i], "excluded_reason": reason}
        if drop:
            total -= len(drop)
            changed = True
    return changed


def apply_caps(
    selection: Sequence[Mapping[str, Any]],
    cfg: PoolConfig | None = None,
    pinned: Collection[str] = (),
) -> list[dict[str, Any]]:
    """Apply the source and region caps; ``pinned`` image sha256s (earlier releases) never go."""
    cfg = cfg or PoolConfig()
    pin = frozenset(pinned)
    rows = [dict(r) for r in selection]
    live = [r for r in rows if retained(r)]
    if any(r.get("region") in (None, "") for r in live):
        raise PoolCapError("region is null on a retained row: the region cap cannot be applied")
    for column, share in (("source_id", cfg.max_source_share), ("region", cfg.max_region_share)):
        distinct = len({r[column] for r in live})
        if live and distinct * share < 1.0 - 1e-9:
            raise PoolCapError(
                f"{distinct} distinct {column} value(s) cannot satisfy a {share:.0%} cap"
            )
    for _ in range(MAX_ROUNDS):
        moved = _trim(rows, "source_id", cfg.max_source_share, CAP_SOURCE, cfg.seed, pin)
        moved = _trim(rows, "region", cfg.max_region_share, CAP_REGION, cfg.seed, pin) or moved
        if not moved:
            break
    _require_feasible(rows, live_before=len(live), cfg=cfg, pinned=pin)
    return rows


def _require_feasible(
    rows: list[dict[str, Any]],
    *,
    live_before: int,
    cfg: PoolConfig,
    pinned: frozenset[str] = frozenset(),
) -> None:
    """Raise, with the numbers, when trimming left an empty or still over-cap pool.

    Source and region caps can each be feasible alone yet jointly infeasible (a skewed
    source x region grid); the greedy trim then empties the pool or stops at MAX_ROUNDS."""
    if not live_before:
        return
    live = [r for r in rows if retained(r)]
    if not live:
        raise PoolCapError(
            f"source cap {cfg.max_source_share:.0%} and region cap {cfg.max_region_share:.0%} are "
            f"jointly infeasible: all {live_before} retained rows were trimmed (empty pool)"
        )
    n_pinned = sum(1 for r in live if r.get("image_sha256") in pinned)
    for column, share in (("source_id", cfg.max_source_share), ("region", cfg.max_region_share)):
        value, n = Counter(r[column] for r in live).most_common(1)[0]
        if n > share * len(live) + 1e-9:
            raise PoolCapError(
                f"caps not met after {MAX_ROUNDS} rounds: {column}={value!r} holds {n} of "
                f"{len(live)} rows ({n / len(live):.1%}) > {share:.0%}; "
                f"source and region caps are jointly infeasible"
                + (f" with {n_pinned} pinned (never trimmed) rows held" if n_pinned else "")
            )
