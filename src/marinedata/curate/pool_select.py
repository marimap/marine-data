"""``curate select-pool``: cross-source pool selection over per-source metadata tables (r3).

Input tables share one schema: ``id, source_id, region, lat, lon, split_group, excluded_reason``
(extra columns are ignored). One output row per input row, never dropped; ``selected`` and
``excluded_reason`` say what happened (first failing stage wins):

    <reason already on the row> -> heldout -> no_gps -> thin_k2 -> thin_temporal / no_capture_time
    -> cap_source / cap_region

* ``heldout``: the row's ``split_group`` (normalised by ``dedup.groups.normalise_group_key``) is in
  the held-out key set; a ``seatizen-session/<session>`` group is also tried as
  ``session:<session>``.
* ``no_gps`` / ``thin_k2``: per source, the 2 m grid of curation.yaml (same ``_thin`` as ``curate
  select``). ``no_gps: exclude`` applies only to a source that has a curation profile saying so;
  other sources without coordinates are kept unthinned.
* ``thin_temporal`` / ``no_capture_time``: sources under ``pool_thin`` (curation.yaml; fixed cameras
  without GPS) are thinned per camera by minimum interval; see ``thin_temporal``.
* caps: ``gates.pool_caps.apply_caps`` (per-source and per-region shares from pool.yaml).

A cap failure is not swallowed: the pre-cap selection is written and the error plus the numbers
are returned in the summary (``cap_error``)."""

from __future__ import annotations

import json
from collections import Counter
from collections.abc import Collection, Iterable, Mapping
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.csv as pacsv
import pyarrow.parquet as pq

from ..dedup.groups import normalise_group_key
from ..gates.pool_caps import PoolCapError, apply_caps
from ..gates.pool_config import PoolConfig
from ..pool_allot import apply_allotments
from .config import CurationConfig
from .pool_fetch_rows import build_fetch_rows, kind_counts
from .pool_plan import apply_source_row_caps
from .select import _hash64, _thin, surrogate_sha
from .thin_temporal import camera_key, parse_capture_time, thin_temporal

OPTIONAL = ("datetime", "url", "member", "dataset_id")  # url/member/dataset_id feed fetch-rows
REQUIRED = ("id", "source_id", "region", "lat", "lon", "split_group", "excluded_reason")


def _read(path: Path) -> pa.Table:
    table = pacsv.read_csv(path) if path.suffix.lower() == ".csv" else pq.read_table(path)
    missing = [c for c in REQUIRED if c not in table.column_names]
    if missing:
        raise KeyError(f"{path}: pool metadata table lacks column(s) {missing}")
    optional = [c for c in OPTIONAL if c in table.column_names]
    return table.select([*REQUIRED, *optional])


def assert_unique_ids(table: pa.Table) -> None:
    """Gate (r6): ``(source_id, id)`` keys the surrogate hash and the fetch join; it must be unique.

    Raises ``ValueError`` naming the first collisions; a table keyed by a basename (sweet-corals
    had 39,825 repeats) must be re-keyed, e.g. by member path, before it is selected.
    """
    seen: set[tuple[str, str]] = set()
    dup: list[tuple[str, str]] = []
    for source, item in zip(
        table.column("source_id").to_pylist(), table.column("id").to_pylist(), strict=True
    ):
        key = (str(source), str(item))
        if key in seen:
            dup.append(key)
        seen.add(key)
    if dup:
        raise ValueError(f"{len(dup)} duplicate (source_id, id) keys, e.g. {sorted(set(dup))[:3]}")


def _group_keys(group: str | None) -> list[str]:
    if not group:
        return []
    keys = [normalise_group_key(group)]
    if group.startswith("seatizen-session/"):
        keys.append(normalise_group_key("session:" + group.split("/", 1)[1]))
    return keys


def _floats(col: Iterable[Any]) -> np.ndarray:
    return np.array([np.nan if v is None else v for v in col], float)


def select_pool_tables(
    table: pa.Table,
    cfg: CurationConfig,
    *,
    heldout: frozenset[str] | set[str] = frozenset(),
    pool_cfg: PoolConfig | None = None,
    apply_cap: bool = True,
    source_max_rows: Mapping[str, int] | None = None,
    pinned: Collection[str] = (),
    allotments: Mapping[str, Any] | None = None,
    excluded_sources: Mapping[str, str] | None = None,
) -> tuple[pa.Table, dict[str, Any]]:
    assert_unique_ids(table)
    n = table.num_rows
    col = {c: table.column(c).to_pylist() for c in REQUIRED}
    stamps = (
        table.column("datetime").to_pylist() if "datetime" in table.column_names else [None] * n
    )
    lat, lon = _floats(col["lat"]), _floats(col["lon"])
    has_gps = ~(np.isnan(lat) | np.isnan(lon)) & ~((lat == 0) & (lon == 0))
    no_gps_exclude = {p.source_id for p in cfg.profiles.values() if p.no_gps == "exclude"}
    held = {normalise_group_key(k) for k in heldout}

    reason: list[str | None] = [
        (str(r).strip() or None) if r else None for r in col["excluded_reason"]
    ]
    barred = excluded_sources or {}
    for i in range(n):
        if reason[i] is None and col["source_id"][i] in barred:
            reason[i] = barred[col["source_id"][i]]  # plan: whole source out of scope
        elif (
            reason[i] is None
            and held
            and any(k in held for k in _group_keys(col["split_group"][i]))
        ):
            reason[i] = "heldout"
        elif reason[i] is None and not has_gps[i] and col["source_id"][i] in no_gps_exclude:
            reason[i] = "no_gps"

    by_source: dict[str, list[int]] = {}
    for i in range(n):
        if reason[i] is None and has_gps[i]:
            by_source.setdefault(col["source_id"][i], []).append(i)
    zeros, nan = np.zeros(n, dtype=np.int64), np.full(n, np.nan)
    for source in sorted(by_source):
        live = np.array(by_source[source], dtype=np.int64)
        rank = np.zeros(n, dtype=np.uint64)
        for i in live:
            rank[i] = _hash64(cfg.seed, str(col["id"][i]))
        keep = _thin(live, zeros, lat, lon, rank, nan, cfg.thin.grid_m, "global")
        for i in live[~keep]:
            reason[i] = "thin_k2"

    for source in sorted(cfg.pool_thin):
        idx = [i for i in range(n) if reason[i] is None and col["source_id"][i] == source]
        if not idx:
            continue
        got = thin_temporal(
            [str(col["id"][i]) for i in idx],
            [camera_key(col["id"][i], col["split_group"][i]) for i in idx],
            [parse_capture_time(str(col["id"][i]), stamps[i]) for i in idx],
            cfg.pool_thin[source].min_interval_min,
        )
        for i, r in zip(idx, got, strict=True):
            reason[i] = r

    row_cut: dict[str, int] = {}
    if source_max_rows:  # plan file: per-source row cap, spread across split_group
        reason, row_cut = apply_source_row_caps(
            reason, col["source_id"], col["id"], col["split_group"], source_max_rows, cfg.seed
        )

    pre_cap = list(reason)
    cap_error: str | None = None
    caps_note = "skipped (apply_cap=False)"
    if apply_cap:
        rows = [
            {
                "image_sha256": surrogate_sha(col["source_id"][i], str(col["id"][i])),
                "source_id": col["source_id"][i],
                "region": col["region"][i],
                "excluded_reason": None,
                "i": i,
            }
            for i in range(n)
            if reason[i] is None
        ]
        try:
            if allotments:  # v1.5.0 interim builds: admit only up to the allotments
                rows = apply_allotments(rows, allotments, pinned, cfg.seed)
            for r in apply_caps(rows, pool_cfg or PoolConfig(seed=cfg.seed), pinned):
                if r["excluded_reason"]:
                    reason[r["i"]] = r["excluded_reason"]
            caps_note = "applied"
        except PoolCapError as exc:
            reason, cap_error, caps_note = pre_cap, str(exc), "FAILED (pre-cap selection written)"

    selected = [r is None for r in reason]
    out = pa.table(
        {
            "item_id": [str(x) for x in col["id"]],
            "source_id": col["source_id"],
            "image_sha256": [
                surrogate_sha(s, str(x)) for s, x in zip(col["source_id"], col["id"], strict=True)
            ],
            "region": col["region"],
            "split_group": col["split_group"],
            "latitude": pa.array([None if np.isnan(v) else v for v in lat], pa.float64()),
            "longitude": pa.array([None if np.isnan(v) else v for v in lon], pa.float64()),
            "selected": selected,
            "excluded_reason": reason,
        }
    )
    live = [i for i in range(n) if selected[i]]
    summary: dict[str, Any] = {
        "rows": n,
        "selected": len(live),
        "by_source": dict(sorted(Counter(col["source_id"][i] for i in live).items())),
        "by_region": dict(sorted(Counter(col["region"][i] for i in live).items())),
        "excluded": dict(sorted(Counter(r for r in reason if r).items())),
        "excluded_by_source": {
            s: dict(
                sorted(
                    Counter(
                        r for i, r in enumerate(reason) if r and col["source_id"][i] == s
                    ).items()
                )
            )
            for s in sorted(set(col["source_id"]))
        },
        "pre_cap_by_source": dict(
            sorted(Counter(col["source_id"][i] for i in range(n) if pre_cap[i] is None).items())
        ),
        "pre_cap_by_region": dict(
            sorted(Counter(col["region"][i] for i in range(n) if pre_cap[i] is None).items())
        ),
        "plan_source_max_rows": dict(sorted((source_max_rows or {}).items())),
        "plan_rows_cut": dict(sorted(row_cut.items())),
        "caps": caps_note,
        "pinned_rows": len(frozenset(pinned)),
        "allotments": bool(allotments),
        "cap_error": cap_error,
        "grid_m": cfg.thin.grid_m,
        "seed": cfg.seed,
        "heldout_keys": len(held),
    }
    return out, summary


def run_select_pool(
    meta: list[Path], out_dir: Path, cfg: CurationConfig, **kw: Any
) -> dict[str, Any]:
    table = pa.concat_tables([_read(p) for p in meta], promote_options="default")
    out, summary = select_pool_tables(table, cfg, **kw)
    out_dir.mkdir(parents=True, exist_ok=True)
    pq.write_table(out, out_dir / "selection.parquet", compression="zstd")
    rows = build_fetch_rows(table, out.column("selected").to_pylist())
    pq.write_table(rows, out_dir / "fetch-rows.parquet", compression="zstd")
    summary["fetch_rows"] = kind_counts(rows)
    (out_dir / "selection-summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True))
    return summary


def pinned_surrogates(pool_dirs: Iterable[Path]) -> frozenset[str]:
    """Surrogate shas (``surrogate_sha(source_id, id)``) of the kept rows of each ``pool.parquet``
    in ``pool_dirs``: the rows of v1.4.0 and of earlier local tranches, which a cap never trims."""
    out: set[str] = set()
    for d in pool_dirs:
        t = pq.read_table(Path(d) / "pool.parquet", columns=["source_id", "id", "excluded_reason"])
        for s, i, why in zip(
            t.column("source_id").to_pylist(),
            t.column("id").to_pylist(),
            t.column("excluded_reason").to_pylist(),
            strict=True,
        ):
            if not why:
                out.add(surrogate_sha(s, str(i)))
    return frozenset(out)
