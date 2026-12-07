"""IMOS P6/P7 inputs for the extended pool dir (mds-pool r41).

  pool_imos_p67.py POOL_DIR IMOS_PRIVACY_PARQUET WEIGHTS EMB_STORE_DIR [--limit N]

Merges the IMOS privacy scan into POOL_DIR/privacy.parquet, embeds the retained IMOS rows with the
pinned SSCD weights (checkpointed under EMB_STORE_DIR, also saved as imos-emb.npz), rebuilds the
row-aligned pool-emb.npy and rewrites privacy_scanned / inputs_digest / dedup_run in
pool-context.json. Originals are kept as *.pre-r41. ``--limit`` embeds only the first N rows (smoke
test; writes nothing into POOL_DIR)."""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

from marinedata.pool_embed import sscd_embed_fn
from marinedata.pool_imos_p67 import (
    aligned_embeddings,
    embed_retained,
    merge_privacy,
    updated_context,
)

SOURCE = "imos-auv-pool"


def _backup(path: Path) -> Path:
    bak = path.with_name(path.name + ".pre-r41")
    if not bak.exists():
        shutil.copy2(path, bak)
    return bak


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("pool")
    ap.add_argument("imos_privacy")
    ap.add_argument("weights")
    ap.add_argument("store")
    ap.add_argument("--limit", type=int)
    a = ap.parse_args(argv)
    pool, store = Path(a.pool), Path(a.store)
    rows = pq.read_table(pool / "pool.parquet").to_pylist()
    embed = sscd_embed_fn(a.weights, threads=4)
    if a.limit:
        rows = [r for r in rows if r["source_id"] == SOURCE][: a.limit]
        shas, vecs = embed_retained(rows, SOURCE, pool, embed, store / "smoke", chunk=10)
        print(f"smoke: {len(shas)} vectors {vecs.shape} norm {np.linalg.norm(vecs, axis=1)[:3]}")
        return 0
    shas, vecs = embed_retained(rows, SOURCE, pool, embed, store / "imos-emb-chunks")
    np.savez(store / "imos-emb.npz", image_sha256=np.array(shas), emb=vecs)
    print(f"embedded {len(shas)} IMOS rows", flush=True)
    base_path = pool / "pool-emb.npy"
    base = np.load(_backup(base_path))
    emb = aligned_embeddings(rows, base, shas, vecs)
    np.save(base_path, emb)
    n_priv = merge_privacy(
        _backup(pool / "privacy.parquet"), Path(a.imos_privacy), pool / "privacy.parquet"
    )
    ctx_path = pool / "pool-context.json"
    ctx = json.loads(_backup(ctx_path).read_text())
    note = (
        f"r41: {len(shas)} imos-auv-pool retained rows embedded with the same SSCD weights; "
        "pool-c rows keep their r26 embeddings; privacy = pool-c + imos-w1 scan"
    )
    ctx_path.write_text(
        json.dumps(updated_context(ctx, rows, n_priv, note), indent=1, sort_keys=True)
    )
    print(f"privacy_scanned {n_priv}; pool-emb {emb.shape}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
