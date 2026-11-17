"""IMOS inputs for the pool gate's P6 (privacy coverage) and P7 (SSCD decon) at the extended build.

* :func:`merge_privacy` appends the IMOS privacy scan to the pool-c scan table (one row per sha).
* :func:`embed_retained` embeds the retained rows of one source in checkpointed chunks (the same
  ``embed_fn`` as ``pool assemble --embedding sscd``), so a crash loses at most one chunk.
* :func:`aligned_embeddings` lays the vectors out row-aligned with ``pool.parquet`` (zeros for
  excluded rows, as ``run_dedup_decon`` does).
* :func:`updated_context` rewrites ``privacy_scanned`` / ``inputs_digest`` / ``dedup_run`` without
  touching the audits or labelled records.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from .gates.pool_caps import retained
from .pool_assemble import inputs_digest

EmbedFn = Callable[[Sequence[Path]], np.ndarray]
CHUNK = 1000


def merge_privacy(base: Path, extra: Path, out: Path) -> int:
    """``base`` + the ``extra`` rows with a new sha -> ``out``. Returns the row count."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    b, e = pq.read_table(base), pq.read_table(extra)
    have = set(b.column("image_sha256").to_pylist())
    keep = [i for i, s in enumerate(e.column("image_sha256").to_pylist()) if s not in have]
    merged = pa.concat_tables([b, e.take(keep).select(b.column_names).cast(b.schema)])
    pq.write_table(merged, out)
    return merged.num_rows


def embed_retained(
    rows: Sequence[Mapping[str, Any]],
    source_id: str,
    pool_dir: Path,
    embed_fn: EmbedFn,
    ckpt_dir: Path,
    chunk: int = CHUNK,
) -> tuple[list[str], np.ndarray]:
    """``(shas, vectors)`` for the retained rows of ``source_id``, in pool order, resumable."""
    live = [r for r in rows if r["source_id"] == source_id and retained(r)]
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    parts = []
    for n, lo in enumerate(range(0, len(live), chunk)):
        f = ckpt_dir / f"chunk-{n:05d}.npy"
        if not f.is_file():
            vecs = embed_fn([pool_dir / r["image_path"] for r in live[lo : lo + chunk]])
            tmp = f.with_suffix(".tmp.npy")
            np.save(tmp, vecs.astype(np.float32))
            tmp.rename(f)
        parts.append(np.load(f))
    vecs = np.concatenate(parts) if parts else np.zeros((0, 512), np.float32)
    if len(vecs) != len(live):
        raise ValueError(f"{len(vecs)} vectors for {len(live)} rows")
    return [r["image_sha256"] for r in live], vecs


def aligned_embeddings(
    rows: Sequence[Mapping[str, Any]],
    base: np.ndarray,
    extra_shas: Sequence[str],
    extra: np.ndarray,
) -> np.ndarray:
    """Row-aligned matrix: ``base`` for the first ``len(base)`` rows, ``extra`` by sha after."""
    out = np.zeros((len(rows), base.shape[1]), np.float32)
    out[: len(base)] = base
    pos = {r["image_sha256"]: i for i, r in enumerate(rows) if i >= len(base)}
    for sha, vec in zip(extra_shas, extra, strict=True):
        out[pos[sha]] = vec
    return out


def updated_context(
    ctx: Mapping[str, Any], rows: Sequence[Mapping[str, Any]], privacy_scanned: int, note: str
) -> dict[str, Any]:
    digest = inputs_digest(rows)
    return {
        **ctx,
        "privacy_scanned": privacy_scanned,
        "inputs_digest": digest,
        "dedup_run": {**ctx["dedup_run"], "inputs_digest": digest, "note": note},
    }
