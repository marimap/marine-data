"""Cascade, near-duplicate and decontamination stages of ``pool assemble`` (mutate nothing in place:
each returns new rows). Rows are never removed; ``excluded_reason`` says why a row is out."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from .pool_assemble import PROXY_BITS, PROXY_HAMMING

PROXY_COS = 1 - 2 * PROXY_HAMMING / PROXY_BITS


def proxy_embedding(phash: bytes) -> np.ndarray:
    """phash bits as +/-1: cosine = 1 - 2*hamming/bits."""
    bits = np.unpackbits(np.frombuffer(phash, np.uint8)).astype(np.float32)
    return bits * 2 - 1


def run_cascade_stage(
    rows: Sequence[dict[str, Any]], pool_dir: Path, cascade_cfg: Any
) -> list[dict[str, Any]]:
    from .curate.cascade import run_cascade

    out = [dict(r) for r in rows]
    idx = [i for i, r in enumerate(out) if r["status"] == "fetched"]
    items = [
        (f"{out[i]['source_id']}\t{out[i]['id']}", pool_dir / out[i]["image_path"]) for i in idx
    ]
    for i, res in zip(idx, run_cascade(items, cascade_cfg), strict=True):
        if res["cascade_reason"]:
            out[i]["excluded_reason"] = "cascade:" + res["cascade_reason"]
            out[i]["curation_reasons"] = [f"cascade:{res['cascade_stage']}"]
        else:
            out[i]["curation_reasons"] = ["cascade_pass"]
    return out


def run_dedup_decon(
    rows: Sequence[dict[str, Any]],
    pool_dir: Path,
    ann_backend: str,
    eval_images: Sequence[Path],
    embed_fn: Callable[[Sequence[Path]], np.ndarray] | None = None,
    min_cos: float = PROXY_COS,
    decon_min_cos: float = PROXY_COS,
) -> tuple[list[dict[str, Any]], np.ndarray, np.ndarray, int]:
    """Cluster live rows (first in sorted order stays, the rest get ``dup:<cluster>``), then flag
    pool rows within the decon threshold of an eval image. Returns rows, pool and eval embeddings
    and the number of decon flags. ``embed_fn`` (paths -> vectors, e.g. SSCD) replaces the
    phash proxy;
    the thresholds then are ``min_cos`` / ``decon_min_cos`` (default: the proxy's)."""
    from .dedup.ann import AnnConfig, decon_flags, self_pairs
    from .dedup.features import features_from_path
    from .dedup.groups import dup_clusters

    out = [dict(r) for r in rows]
    live = [i for i, r in enumerate(out) if r["status"] == "fetched" and not r["excluded_reason"]]
    if embed_fn is None:
        e_pool = np.zeros((len(out), PROXY_BITS), np.float32)
        for i in live:
            e_pool[i] = proxy_embedding(features_from_path(pool_dir / out[i]["image_path"]).phash)
    else:
        vecs = embed_fn([pool_dir / out[i]["image_path"] for i in live])
        e_pool = np.zeros((len(out), vecs.shape[1]), np.float32)
        e_pool[live] = vecs
    ann = AnnConfig.from_yaml(None).replace(
        backend=ann_backend, min_cos=min_cos, decon_min_cos=decon_min_cos
    )
    shas = [out[i]["image_sha256"] for i in live]
    pairs = self_pairs(e_pool[live], ann) if len(live) > 1 else ([], [], [])
    clusters = dup_clusters(
        tuple(shas), tuple((shas[a], shas[b]) for a, b in zip(pairs[0], pairs[1], strict=True))
    )
    seen: set[str] = set()
    for i in live:
        cid = clusters[out[i]["image_sha256"]]
        out[i]["dup_cluster_id"] = cid
        if cid in seen:
            out[i]["excluded_reason"] = f"dup:{cid}"
        else:
            seen.add(cid)
    if not eval_images:
        ev = np.zeros((0, e_pool.shape[1]), np.float32)
    elif embed_fn is not None:
        ev = embed_fn(list(eval_images))
    else:
        ev = np.stack([proxy_embedding(features_from_path(p).phash) for p in eval_images])
    flags = decon_flags(e_pool, ev, ann, [p.name for p in eval_images]) if len(ev) else []
    for f in flags:
        r = out[f.pool_idx]
        if not r["excluded_reason"]:
            r["excluded_reason"] = "decon:" + f.reason
            r["curation_reasons"] = [*r["curation_reasons"], "decon"]
    return out, e_pool, ev, len(flags)
