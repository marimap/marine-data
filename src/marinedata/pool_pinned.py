"""Pinned dedup for extend releases: released rows are never re-clustered, never dropped.

A union-find over old + new rows would merge released components and drop released rows, and the
reuse build raises on any dropped previous row. So the dedup runs in two steps:

1. union-find over the NEW rows only (``run_dedup_decon``: first in sorted order stays);
2. :func:`~marinedata.pool_imos_pilot.dup_vs_pool` of the survivors against every pinned row: the
   previous release's kept rows plus rows accepted in an earlier tranche.

A new row that sits between two released rows therefore drops itself, and drops nothing else."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from .pool_imos_pilot import dup_vs_pool


class PinnedReferenceError(ValueError):
    """The pinned reference cannot be built (row-count mismatch between table and embeddings)."""


def pinned_reference(
    pool_dir: Path, extra: Sequence[np.ndarray] = ()
) -> tuple[np.ndarray, frozenset[str]]:
    """Kept-row embeddings and image sha256s of ``pool_dir`` (``pool.parquet`` + ``pool-emb.npy``).

    ``extra`` are embeddings of rows accepted in an earlier tranche, appended after the kept ones.
    Raises when the table and the array differ in length: a stale or swapped file would otherwise
    apply the wrong mask silently."""
    import pyarrow.parquet as pq

    table = pq.read_table(
        Path(pool_dir) / "pool.parquet", columns=["image_sha256", "excluded_reason"]
    )
    emb = np.load(Path(pool_dir) / "pool-emb.npy", mmap_mode="r")
    if table.num_rows != len(emb):
        raise PinnedReferenceError(
            f"{pool_dir}: pool.parquet has {table.num_rows} rows, pool-emb.npy {len(emb)}"
        )
    reasons, shas = (
        table.column("excluded_reason").to_pylist(),
        table.column("image_sha256").to_pylist(),
    )
    kept = np.array([not r for r in reasons], dtype=bool)
    kept_shas = [s for s, k in zip(shas, kept, strict=True) if k]
    if len(set(kept_shas)) != len(
        kept_shas
    ):  # alignment is by sha: a repeated kept sha is a defect
        raise PinnedReferenceError(f"{pool_dir}: kept image_sha256 is not unique")
    parts = [np.asarray(emb[kept], dtype=np.float32), *(np.asarray(e, np.float32) for e in extra)]
    ref = np.concatenate(parts) if len(parts) > 1 else parts[0]
    return ref, frozenset(kept_shas)


def pinned_dedup(
    rows: Sequence[dict[str, Any]],
    pool_dir: Path,
    embed_fn: Callable[[Sequence[Path]], np.ndarray],
    eval_images: Sequence[Path],
    ref: np.ndarray,
    min_cos: float = 0.75,
    decon_min_cos: float = 0.75,
    ann_backend: str = "exact",
) -> tuple[list[dict[str, Any]], np.ndarray, int]:
    """Union-find over ``rows`` only, decon against the eval images, then dup against ``ref``.
    Returns the rows, their embeddings (aligned) and the decon flag count."""
    from .pool_stages import run_dedup_decon

    out, emb, _ev, n_decon = run_dedup_decon(
        rows, pool_dir, ann_backend, eval_images, embed_fn, min_cos, decon_min_cos
    )
    return dup_vs_pool(out, emb, ref, min_cos), emb, n_decon
