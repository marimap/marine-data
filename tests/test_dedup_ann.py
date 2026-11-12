"""ANN dedup/decon: recall vs the exact reference, streaming, decon flags, backend errors."""

from __future__ import annotations

import numpy as np
import pytest

from marinedata.dedup import ann
from marinedata.dedup.ann import AnnConfig, AnnError


def clustered(n: int, d: int, seed: int = 0, clusters: int = 200) -> np.ndarray:
    rng = np.random.default_rng(seed)
    centres = rng.normal(size=(clusters, d)).astype(np.float32)
    lab = rng.integers(0, clusters, n)
    return (centres[lab] + 0.25 * rng.normal(size=(n, d))).astype(np.float32)


def small_cfg(backend: str, **kw: object) -> AnnConfig:
    base = AnnConfig(backend=backend, k=10, batch=8192)
    return base.replace(ivf={**base.ivf, "nlist": 256, "nprobe": 24}, **kw)


def test_ivf_recall_at_10_vs_exact_50k() -> None:
    x = clustered(50_000, 32)
    exact = ann.build_index(small_cfg("exact"), x)
    approx = ann.build_index(small_cfg("ivf"), x)
    q = x[np.random.default_rng(1).choice(len(x), 2000, replace=False)]
    _, ei = exact.query(q, 10)
    _, ai = approx.query(q, 10)
    assert ann.recall_at_k(ai, ei) >= 0.98


def test_self_pairs_unique_sorted_and_streamed_batches_agree() -> None:
    x = clustered(3000, 16, clusters=50)
    cfg = small_cfg("exact", min_cos=0.9)
    i1, j1, c1 = ann.self_pairs(x, cfg)
    i2, j2, _ = ann.self_pairs(x, cfg.replace(batch=500))
    assert (i1 < j1).all() and len(set(zip(i1.tolist(), j1.tolist(), strict=True))) == len(i1)
    assert (i1 == i2).all() and (j1 == j2).all() and (c1 >= 0.9 - 1e-5).all()


def test_decon_flags_carry_reason_and_nothing_dropped() -> None:
    rng = np.random.default_rng(3)
    evalset = rng.normal(size=(200, 24)).astype(np.float32)
    pool = rng.normal(size=(300, 24)).astype(np.float32)
    pool[7] = evalset[11] + 0.01 * rng.normal(size=24)
    flags = ann.decon_flags(
        pool, evalset, small_cfg("exact"), eval_ids=[f"e{i}" for i in range(200)]
    )
    assert [(f.pool_idx, f.eval_idx) for f in flags] == [(7, 11)]
    assert "e11" in flags[0].reason and flags[0].cos > 0.99


def test_missing_optional_backend_raises() -> None:
    for name, mod in (("faiss", "faiss"), ("hnsw", "hnswlib")):
        try:
            __import__(mod)
        except ImportError:
            with pytest.raises(AnnError):
                ann.make_index(AnnConfig(backend=name), 10)


def test_yaml_config_loads_and_rejects_unknown_backend() -> None:
    cfg = AnnConfig.from_yaml()
    assert cfg.k == 10 and cfg.hnsw["M"] == 32 and cfg.decon_min_cos == 0.75
    with pytest.raises(AnnError):
        AnnConfig.from_dict({"ann": {"backend": "annoy"}})
