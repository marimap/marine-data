"""v1.5.0 tranches (mds-pool r47).

  pool_e_tranche.py chain DIR --metadata D [D...] --ref POOL_DIR [--extra-from DIR...] [--limit N]
  pool_e_tranche.py gate DIR [--out sweet-gate.json]
  pool_e_tranche.py select OUT --base POOL_DIR --tranche NAME=DIR [...] [--expect SRC:N:RET ...]
                           [--max-source-share F] [--max-region-share F]
  pool_e_tranche.py prune OUT --shards DIR --tranche NAME=DIR [...]

chain: cascade + SSCD + pinned dedup + privacy of a `pool fetch` dir (pool.parquet, pool-emb.npy).
gate: marginal retention (kept / fetched) of a chained dir and the go / stop decision (>= 0.20).
select: BASE (pinned: its kept rows) + tranches -> OUT pool dir under the v1.5.0 allotments + caps.
  The share options override the 40 % / 35 % defaults for this selection only (v1.6.1 cap override).
prune: delete the stored image of each kept tranche row whose bytes are in the released shards."""

from __future__ import annotations

import argparse
import dataclasses
import json
import sys
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

from marinedata.gates.pool_caps import retained
from marinedata.gates.pool_config import PoolConfig
from marinedata.pool_tranche import chain_fetch_dir, merge_pool, prune_exported_images, sweet_gate


def _tranches(items: list[str]) -> list[tuple[str, Path]]:
    return [(n, Path(d).expanduser()) for n, d in (i.split("=", 1) for i in items)]


def _kept_emb(d: Path) -> np.ndarray:
    keep = np.array([retained(r) for r in pq.read_table(d / "pool.parquet").to_pylist()], bool)
    return np.load(d / "pool-emb.npy")[keep]


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("chain")
    c.add_argument("dir", type=Path)
    c.add_argument("--metadata", type=Path, nargs="+", required=True)
    c.add_argument("--ref", type=Path, required=True)
    c.add_argument("--extra-from", type=Path, nargs="*", default=[])
    c.add_argument("--limit", type=int)
    g = sub.add_parser("gate")
    g.add_argument("dir", type=Path)
    g.add_argument("--out", type=Path)
    s = sub.add_parser("select")
    s.add_argument("out", type=Path)
    s.add_argument("--base", type=Path, required=True)
    s.add_argument("--tranche", action="append", default=[])
    s.add_argument("--expect", action="append", default=[], help="SOURCE:CANDIDATES:RETENTION")
    s.add_argument("--max-source-share", type=float, help="override the per-source cap (D10)")
    s.add_argument("--max-region-share", type=float, help="override the per-region cap (D10)")
    p = sub.add_parser("prune")
    p.add_argument("out", type=Path)
    p.add_argument("--shards", type=Path, required=True)
    p.add_argument("--tranche", action="append", default=[])
    a = ap.parse_args(argv)
    if a.cmd == "chain":
        extra = [_kept_emb(d) for d in a.extra_from if (d / "pool-emb.npy").is_file()]
        stats = chain_fetch_dir(a.dir, a.metadata, a.ref, extra, a.limit)
    elif a.cmd == "gate":
        stats = sweet_gate(a.dir / "pool.parquet", a.out or a.dir / "sweet-gate.json")
    elif a.cmd == "select":
        expect = [(x.split(":")[0], int(x.split(":")[1]), float(x.split(":")[2])) for x in a.expect]
        over = {
            k: v
            for k, v in (
                ("max_source_share", a.max_source_share),
                ("max_region_share", a.max_region_share),
            )
            if v is not None
        }
        cfg = dataclasses.replace(PoolConfig(), **over)
        stats = merge_pool(a.base, _tranches(a.tranche), a.out, expect, cfg)
        (a.out / "select-summary.json").write_text(json.dumps(stats, indent=1, sort_keys=True))
        stats.pop("allotments")
    else:
        stats = prune_exported_images(a.out, _tranches(a.tranche), a.shards)
    print(json.dumps(stats, indent=1, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
