"""``curate select``: metadata-only pool selection. One output row per candidate item, never
dropped; ``selected`` + ``excluded_reason`` say what happened (first failing stage wins).

Stage order: unparsed_id, unpublished, heldout, platform, depth, no_gps, thin_k2, then the
source / region caps (``gates.pool_caps.apply_caps``). All thresholds come from curation.yaml."""

from __future__ import annotations

import hashlib
import json
import re
from collections import Counter
from collections.abc import Iterable
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.csv as pacsv
import pyarrow.parquet as pq

from ..dedup.groups import normalise_group_key
from ..gates.pool_caps import apply_caps
from ..gates.pool_config import PoolConfig
from .config import CurationConfig, Profile

STAGES = ("unparsed_id", "unpublished", "heldout", "platform", "depth", "no_gps", "thin_k2")
M_PER_DEG = 111320.0


def _col(table: pa.Table, name: str | None, n: int) -> list[Any]:
    if name is None:
        return [None] * n
    if name not in table.column_names:
        raise KeyError(f"metadata has no column {name!r} (profile expects it)")
    return table[name].to_pylist()


def _hash64(seed: int, key: str) -> int:
    return int.from_bytes(hashlib.sha256(f"{seed}:{key}".encode()).digest()[:8], "big")


def surrogate_sha(source_id: str, item_id: str) -> str:
    """Stand-in for image_sha256 on a metadata-only row (nothing is fetched yet)."""
    return hashlib.sha256(f"{source_id}:{item_id}".encode()).hexdigest()


def _stem(m: re.Match[str]) -> str:
    """Held-out key body: casefolded session stem (no platform index) when the regex has one."""
    g = m.groupdict()
    return normalise_group_key("session:" + (g.get("stem") or g["session"])).removeprefix(
        "session:"
    )


def heldout_keys_from_ids(ids: Iterable[str], profile: Profile) -> set[str]:
    """``session:`` keys of a labelled eval source's file names (e.g. seatizen-seg COCO json)."""
    rx = re.compile(profile.session_regex)
    return {f"session:{_stem(m)}" for i in ids if (m := rx.match(str(i).split("/")[-1]))}


def heldout_keys_from_coco(path: Path, profile: Profile) -> set[str]:
    images = json.loads(Path(path).read_text())["images"]
    return heldout_keys_from_ids((i["file_name"] for i in images), profile)


def _thin(
    live: np.ndarray,
    sess: np.ndarray,
    lat: np.ndarray,
    lon: np.ndarray,
    rank: np.ndarray,
    sharp: np.ndarray,
    grid_m: float,
    scope: str,
) -> np.ndarray:
    """Boolean mask over ``live`` indices that survive: best row per (session, cell)."""
    la, lo = lat[live], lon[live]
    iy = np.floor(la * M_PER_DEG / grid_m).astype(np.int64)
    ix = np.floor(lo * M_PER_DEG * np.cos(np.radians(la)) / grid_m).astype(np.int64)
    sc = sess[live] if scope == "session" else np.zeros(len(live), dtype=np.int64)
    # sharpest first (NaN last), then lowest seeded hash
    sh = np.where(np.isnan(sharp[live]), np.inf, -sharp[live])
    order = np.lexsort((rank[live], sh, ix, iy, sc))
    s_iy, s_ix, s_sc = iy[order], ix[order], sc[order]
    first = np.ones(len(order), dtype=bool)
    first[1:] = (s_iy[1:] != s_iy[:-1]) | (s_ix[1:] != s_ix[:-1]) | (s_sc[1:] != s_sc[:-1])
    keep = np.zeros(len(live), dtype=bool)
    keep[order[first]] = True
    return keep


def select_table(
    table: pa.Table,
    profile: Profile,
    cfg: CurationConfig,
    *,
    heldout: set[str] = frozenset(),  # type: ignore[assignment]
    pool_cfg: PoolConfig | None = None,
    apply_cap: bool = True,
) -> tuple[pa.Table, dict[str, Any]]:
    n = table.num_rows
    ids = [str(x) for x in _col(table, profile.id_col, n)]
    paths = _col(table, profile.path_col, n)
    dois = _col(table, profile.doi_col, n)
    depths = _col(table, profile.depth_col, n)
    rx = re.compile(profile.session_regex)
    nan = float("nan")
    lat = np.array([nan if v is None else v for v in _col(table, profile.lat_col, n)], float)
    lon = np.array([nan if v is None else v for v in _col(table, profile.lon_col, n)], float)
    sharp = np.array(
        [nan if v is None else v for v in _col(table, profile.sharpness_col, n)], float
    )
    has_gps = ~(np.isnan(lat) | np.isnan(lon)) & ~((lat == 0) & (lon == 0))

    reason: list[str | None] = [None] * n
    sessions: list[str] = [""] * n
    stems: list[str] = [""] * n
    platforms: list[str] = [""] * n
    regions: list[str] = [cfg.unknown_region] * n
    for i, name in enumerate(ids):
        m = rx.match(name)
        if m is None:
            reason[i] = "unparsed_id"
            continue
        g = m.groupdict()
        sessions[i] = g["session"]
        stems[i] = _stem(m)
        platforms[i] = (g.get("platform") or "").upper()
        regions[i] = cfg.region_map.get(g.get("country") or "", cfg.unknown_region)
        if profile.path_col and paths[i] is None:
            reason[i] = "unpublished"
        elif heldout and (
            f"session:{stems[i]}" in heldout
            or (dois[i] and normalise_group_key(f"doi:{dois[i]}") in heldout)
        ):
            reason[i] = "heldout"
        elif platforms[i] in {p.upper() for p in profile.exclude_platforms}:
            reason[i] = "platform"
        elif (
            profile.depth_range_m
            and depths[i] is not None
            and not (profile.depth_range_m[0] <= depths[i] <= profile.depth_range_m[1])
        ):
            reason[i] = "depth"
        elif not has_gps[i] and profile.no_gps == "exclude":
            reason[i] = "no_gps"

    alive = np.array([r is None for r in reason])
    gps_live = np.flatnonzero(alive & has_gps)
    if len(gps_live):
        codes = {s: k for k, s in enumerate(sorted({sessions[i] for i in gps_live}))}
        sess = np.zeros(n, dtype=np.int64)
        rank = np.zeros(n, dtype=np.uint64)
        for i in gps_live:
            sess[i] = codes[sessions[i]]
            rank[i] = _hash64(cfg.seed, ids[i])
        keep = _thin(gps_live, sess, lat, lon, rank, sharp, cfg.thin.grid_m, cfg.thin.scope)
        for i in gps_live[~keep]:
            reason[i] = "thin_k2"

    caps_note = "skipped (apply_cap=False)"
    if apply_cap:
        live_idx = [i for i in range(n) if reason[i] is None]
        rows = [
            {
                "image_sha256": surrogate_sha(profile.source_id, ids[i]),
                "source_id": profile.source_id,
                "region": regions[i],
                "excluded_reason": None,
                "i": i,
            }
            for i in live_idx
        ]
        for r in apply_caps(rows, pool_cfg or PoolConfig(seed=cfg.seed)):
            if r["excluded_reason"]:
                reason[r["i"]] = r["excluded_reason"]
        caps_note = "applied"

    out = pa.table(
        {
            "item_id": ids,
            "source_id": [profile.source_id] * n,
            "image_sha256": [surrogate_sha(profile.source_id, x) for x in ids],
            "session": sessions,
            "region": regions,
            "platform": platforms,
            "relative_path": paths,
            "latitude": pa.array(np.where(np.isnan(lat), None, lat).tolist(), pa.float64()),
            "longitude": pa.array(np.where(np.isnan(lon), None, lon).tolist(), pa.float64()),
            "selected": [r is None for r in reason],
            "excluded_reason": reason,
        }
    )
    counts = Counter(r for r in reason if r)
    summary = {
        "rows": n,
        "selected": sum(r is None for r in reason),
        "excluded": dict(sorted(counts.items())),
        "caps": caps_note,
        "grid_m": cfg.thin.grid_m,
        "thin_scope": cfg.thin.scope,
        "seed": cfg.seed,
        "heldout_keys": len(heldout),
    }
    return out, summary


def run_select(
    meta: list[Path], out_dir: Path, profile: Profile, cfg: CurationConfig, **kw: Any
) -> dict[str, Any]:
    def read(p: Path) -> pa.Table:
        return pacsv.read_csv(p) if p.suffix.lower() == ".csv" else pq.read_table(p)

    table = pa.concat_tables([read(p) for p in meta], promote_options="default")
    out, summary = select_table(table, profile, cfg, **kw)
    out_dir.mkdir(parents=True, exist_ok=True)
    pq.write_table(out, out_dir / "selection.parquet")
    (out_dir / "selection-summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True))
    return summary
