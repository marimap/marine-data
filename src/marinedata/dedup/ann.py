"""Approximate nearest-neighbour search for dedup and decontamination at 1M scale (ROADMAP C.7).

One small interface (:class:`AnnIndex`: ``train`` / ``add`` / ``query``) over cosine similarity
of L2-normalised vectors. Backends: ``exact`` (numpy reference), ``ivf`` (pure-numpy IVF, the
no-dependency fallback), ``faiss`` and ``hnsw`` (optional packages; requesting one that is not
installed RAISES, it never silently falls back). Everything is streamed in batches so RAM is
bounded by the index, not by a full similarity matrix. Thresholds come from ``configs/dedup.yaml``.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol

import numpy as np

BACKENDS = ("exact", "ivf", "faiss", "hnsw")
DEFAULT_CONFIG = Path(__file__).resolve().parents[3] / "configs" / "dedup.yaml"


class AnnError(RuntimeError):
    pass


@dataclass(frozen=True)
class AnnConfig:
    backend: str = "exact"
    k: int = 10
    min_cos: float = 0.50
    block: int = 4096
    batch: int = 65536
    seed: int = 0
    ivf: dict[str, int] = field(
        default_factory=lambda: {
            "nlist": 4096,
            "nprobe": 32,
            "train_per_list": 39,
            "kmeans_iters": 8,
        }
    )
    faiss: dict[str, int] = field(
        default_factory=lambda: {"nlist": 4096, "nprobe": 32, "pq_m": 64, "pq_bits": 8}
    )
    hnsw: dict[str, int] = field(
        default_factory=lambda: {"M": 32, "ef_construction": 200, "ef_search": 128}
    )
    decon_min_cos: float = 0.75
    decon_k: int = 10

    def replace(self, **kw: object) -> AnnConfig:
        return AnnConfig(**{**self.__dict__, **kw})  # type: ignore[arg-type]

    @classmethod
    def from_dict(cls, doc: dict) -> AnnConfig:  # type: ignore[type-arg]
        ann, decon = dict(doc.get("ann", {})), doc.get("decon", {})
        base = cls()
        for key in ("ivf", "faiss", "hnsw"):
            ann[key] = {**getattr(base, key), **ann.get(key, {})}
        cfg = cls(
            **ann,
            decon_min_cos=decon.get("min_cos", base.decon_min_cos),
            decon_k=decon.get("k", base.decon_k),
        )
        if cfg.backend not in BACKENDS:
            raise AnnError(f"unknown ann backend {cfg.backend!r}; expected one of {BACKENDS}")
        return cfg

    @classmethod
    def from_yaml(cls, path: str | Path | None = None) -> AnnConfig:
        import yaml

        p = Path(path) if path else DEFAULT_CONFIG
        return cls.from_dict(yaml.safe_load(p.read_text()) or {})


def normalise(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, np.float32)
    n = np.linalg.norm(x, axis=1, keepdims=True)
    return x / np.maximum(n, 1e-12)


class AnnIndex(Protocol):
    def train(self, sample: np.ndarray) -> None: ...
    def add(self, batch: np.ndarray) -> None: ...
    def query(self, q: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
        """Return ``(sims, ids)`` of shape ``(len(q), k)``; missing slots are ``-inf`` / ``-1``."""
        ...


def _pad(vals: np.ndarray, idx: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
    if vals.shape[1] >= k:
        return vals, idx
    p = k - vals.shape[1]
    return (
        np.pad(vals, ((0, 0), (0, p)), constant_values=-np.inf),
        np.pad(idx, ((0, 0), (0, p)), constant_values=-1),
    )


def _topk(sims: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
    k = min(k, sims.shape[1])
    part = np.argpartition(-sims, k - 1, axis=1)[:, :k]
    vals = np.take_along_axis(sims, part, 1)
    order = np.argsort(-vals, axis=1, kind="stable")
    return np.take_along_axis(vals, order, 1), np.take_along_axis(part, order, 1)


class _Store:
    """Preallocated vector store (no list-of-chunks doubling)."""

    def __init__(self, capacity: int, dim: int | None = None) -> None:
        self.cap, self.n = capacity, 0
        self.v: np.ndarray | None = None
        if dim:
            self.v = np.empty((capacity, dim), np.float32)

    def append(self, batch: np.ndarray) -> slice:
        if self.v is None:
            self.v = np.empty((self.cap, batch.shape[1]), np.float32)
        if self.n + len(batch) > self.cap:
            raise AnnError(f"index capacity {self.cap} exceeded")
        sl = slice(self.n, self.n + len(batch))
        self.v[sl] = batch
        self.n += len(batch)
        return sl


class ExactIndex:
    """Reference: blocked brute-force cosine search."""

    def __init__(self, capacity: int, cfg: AnnConfig) -> None:
        self.store, self.block = _Store(capacity), cfg.block

    def train(self, sample: np.ndarray) -> None:
        return None

    def add(self, batch: np.ndarray) -> None:
        self.store.append(normalise(batch))

    def query(self, q: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
        base = self.store.v[: self.store.n]  # type: ignore[index]
        q = normalise(q)
        vals, ids = [], []
        for lo in range(0, len(q), self.block):
            v, i = _topk(q[lo : lo + self.block] @ base.T, k)
            vals.append(v)
            ids.append(i)
        return _pad(np.concatenate(vals), np.concatenate(ids).astype(np.int64), k)


class IvfIndex:
    """Pure-numpy inverted-file index (spherical k-means lists, ``nprobe`` probed per query)."""

    def __init__(self, capacity: int, cfg: AnnConfig) -> None:
        self.cfg, self.p = cfg, cfg.ivf
        self.store, self.assign = _Store(capacity), np.empty(capacity, np.int32)
        self.centroids: np.ndarray | None = None
        self._frozen = False

    def train(self, sample: np.ndarray) -> None:
        x = normalise(sample)
        nlist = max(1, min(int(self.p["nlist"]), len(x) // max(1, int(self.p["train_per_list"]))))
        rng = np.random.default_rng(self.cfg.seed)
        c = x[rng.choice(len(x), nlist, replace=False)].copy()
        for _ in range(int(self.p["kmeans_iters"])):
            a = self._nearest(x, c)
            sums = np.zeros_like(c)
            np.add.at(sums, a, x)
            cnt = np.bincount(a, minlength=nlist)
            empty = cnt == 0
            sums[empty] = x[rng.choice(len(x), int(empty.sum()))] if empty.any() else sums[empty]
            c = normalise(sums)
        self.centroids = c

    @staticmethod
    def _nearest(x: np.ndarray, c: np.ndarray, step: int = 8192) -> np.ndarray:
        return np.concatenate(
            [np.argmax(x[lo : lo + step] @ c.T, axis=1) for lo in range(0, len(x), step)]
        ).astype(np.int32)

    def add(self, batch: np.ndarray) -> None:
        if self.centroids is None:
            raise AnnError("ivf index must be trained before add()")
        if self._frozen:
            raise AnnError("ivf index is frozen after the first query")
        x = normalise(batch)
        sl = self.store.append(x)
        self.assign[sl] = self._nearest(x, self.centroids)

    def _freeze(self) -> None:
        n = self.store.n
        order = np.argsort(self.assign[:n], kind="stable")
        self.store.v = self.store.v[:n][order]  # type: ignore[index]
        self.ids = order.astype(np.int64)
        nlist = len(self.centroids)  # type: ignore[arg-type]
        self.off = np.concatenate([[0], np.cumsum(np.bincount(self.assign[:n], minlength=nlist))])
        self._frozen = True

    def query(self, q: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
        if not self._frozen:
            self._freeze()
        q = normalise(q)
        out_v, out_i = [], []
        for lo in range(0, len(q), self.cfg.block * 4):
            v, i = self._query_block(q[lo : lo + self.cfg.block * 4], k)
            out_v.append(v)
            out_i.append(i)
        return np.concatenate(out_v), np.concatenate(out_i)

    def _query_block(self, q: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
        cents = self.centroids
        nprobe = min(int(self.p["nprobe"]), len(cents))  # type: ignore[arg-type]
        probes = np.argpartition(-(q @ cents.T), nprobe - 1, axis=1)[:, :nprobe]  # type: ignore[union-attr]
        flat_l, flat_r = probes.ravel(), np.repeat(np.arange(len(q)), nprobe)
        order = np.argsort(flat_l, kind="stable")
        flat_l, flat_r = flat_l[order], flat_r[order]
        bounds = np.searchsorted(flat_l, np.arange(len(cents) + 1))  # type: ignore[arg-type]
        rs, ss, ii = [], [], []
        vec = self.store.v
        for lst in np.flatnonzero(np.diff(bounds)):
            s, e = self.off[lst], self.off[lst + 1]
            if e == s:
                continue
            rows = flat_r[bounds[lst] : bounds[lst + 1]]
            sims = q[rows] @ vec[s:e].T  # type: ignore[index]
            v, j = _topk(sims, k)
            rs.append(np.repeat(rows, v.shape[1]))
            ss.append(v.ravel())
            ii.append(self.ids[s:e][j].ravel())
        vals = np.full((len(q), k), -np.inf, np.float32)
        ids = np.full((len(q), k), -1, np.int64)
        if rs:
            r, s_, i_ = np.concatenate(rs), np.concatenate(ss), np.concatenate(ii)
            o = np.lexsort((-s_, r))
            r, s_, i_ = r[o], s_[o], i_[o]
            rank = np.arange(len(r)) - np.searchsorted(r, r)
            keep = rank < k
            vals[r[keep], rank[keep]] = s_[keep]
            ids[r[keep], rank[keep]] = i_[keep]
        return vals, ids


class FaissIndex:
    """FAISS IVF-PQ over inner product (needs ``faiss``; not a project dependency)."""

    def __init__(self, capacity: int, cfg: AnnConfig) -> None:
        try:
            import faiss
        except ImportError as exc:
            raise AnnError("backend 'faiss' requested but faiss is not installed") from exc
        self.faiss, self.p, self.index = faiss, cfg.faiss, None
        self.seed = cfg.seed

    def train(self, sample: np.ndarray) -> None:
        f, p = self.faiss, self.p
        x = normalise(sample)
        d = x.shape[1]
        nlist = max(1, min(int(p["nlist"]), len(x) // 39))
        m = int(p["pq_m"])
        while d % m:
            m -= 1
        idx = f.IndexIVFPQ(f.IndexFlatIP(d), d, nlist, m, int(p["pq_bits"]), f.METRIC_INNER_PRODUCT)
        idx.train(x)
        idx.nprobe = int(p["nprobe"])
        self.index = idx

    def add(self, batch: np.ndarray) -> None:
        if self.index is None:
            raise AnnError("faiss index must be trained before add()")
        self.index.add(normalise(batch))

    def query(self, q: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
        v, i = self.index.search(normalise(q), k)  # type: ignore[union-attr]
        return np.where(i < 0, -np.inf, v).astype(np.float32), i.astype(np.int64)


class HnswIndex:
    """hnswlib HNSW over inner product (needs ``hnswlib``; not a project dependency)."""

    def __init__(self, capacity: int, cfg: AnnConfig) -> None:
        try:
            import hnswlib
        except ImportError as exc:
            raise AnnError("backend 'hnsw' requested but hnswlib is not installed") from exc
        self.mod, self.p, self.cap, self.seed = hnswlib, cfg.hnsw, capacity, cfg.seed
        self.index, self.n = None, 0

    def train(self, sample: np.ndarray) -> None:
        idx = self.mod.Index(space="ip", dim=sample.shape[1])
        idx.init_index(
            max_elements=self.cap,
            M=int(self.p["M"]),
            ef_construction=int(self.p["ef_construction"]),
            random_seed=self.seed,
        )
        idx.set_ef(int(self.p["ef_search"]))
        self.index = idx

    def add(self, batch: np.ndarray) -> None:
        if self.index is None:
            raise AnnError("hnsw index must be trained before add()")
        ids = np.arange(self.n, self.n + len(batch))
        self.index.add_items(normalise(batch), ids)
        self.n += len(batch)

    def query(self, q: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
        k_eff = min(k, self.n)
        i, dist = self.index.knn_query(normalise(q), k=k_eff)  # type: ignore[union-attr]
        return _pad((1.0 - dist).astype(np.float32), i.astype(np.int64), k)


_FACTORY: dict[str, Callable[[int, AnnConfig], AnnIndex]] = {
    "exact": ExactIndex,
    "ivf": IvfIndex,
    "faiss": FaissIndex,
    "hnsw": HnswIndex,
}


def make_index(cfg: AnnConfig, capacity: int) -> AnnIndex:
    if cfg.backend not in _FACTORY:
        raise AnnError(f"unknown ann backend {cfg.backend!r}; expected one of {BACKENDS}")
    return _FACTORY[cfg.backend](capacity, cfg)


def batches(x: np.ndarray, size: int) -> Iterator[np.ndarray]:
    """Row batches of ``x`` as float32 (``x`` may be float16 or a memmap)."""
    for lo in range(0, len(x), size):
        yield np.asarray(x[lo : lo + size], np.float32)


def build_index(cfg: AnnConfig, source: np.ndarray) -> AnnIndex:
    """Train on a seeded sample of ``source`` and add it in streaming batches."""
    index = make_index(cfg, len(source))
    need = int(cfg.ivf["nlist"] * cfg.ivf["train_per_list"])
    rng = np.random.default_rng(cfg.seed)
    pick = np.sort(rng.choice(len(source), min(len(source), max(need, 1)), replace=False))
    index.train(np.asarray(source[pick], np.float32))
    for b in batches(source, cfg.batch):
        index.add(b)
    return index


def _pairs(rows: np.ndarray, vals: np.ndarray, ids: np.ndarray, min_cos: float, self_join: bool):  # type: ignore[no-untyped-def]
    r = np.repeat(rows[:, None], ids.shape[1], axis=1)
    keep = (vals >= min_cos) & (ids >= 0)
    if self_join:
        keep &= ids != r
    a, b, c = r[keep], ids[keep], vals[keep]
    return (np.minimum(a, b), np.maximum(a, b), c) if self_join else (a, b, c)


def self_pairs(
    source: np.ndarray, cfg: AnnConfig, index: AnnIndex | None = None
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Streamed self-join: unique ``(i, j, cos)`` with ``i < j`` and ``cos >= cfg.min_cos``."""
    index = index or build_index(cfg, source)
    ii, jj, cc = [], [], []
    for lo, q in zip(range(0, len(source), cfg.batch), batches(source, cfg.batch), strict=True):
        vals, ids = index.query(q, cfg.k + 1)
        a, b, c = _pairs(np.arange(lo, lo + len(q)), vals, ids, cfg.min_cos, True)
        ii.append(a)
        jj.append(b)
        cc.append(c)
    i, j, c = (np.concatenate(x) if x else np.empty(0) for x in (ii, jj, cc))
    if len(i) == 0:
        return i.astype(np.int64), j.astype(np.int64), c.astype(np.float32)
    key = i.astype(np.int64) * np.int64(len(source)) + j
    _, first = np.unique(key, return_index=True)
    return i[first].astype(np.int64), j[first].astype(np.int64), c[first].astype(np.float32)


@dataclass(frozen=True)
class DeconFlag:
    pool_idx: int
    eval_idx: int
    cos: float
    reason: str


def decon_flags(
    pool: np.ndarray,
    evalset: np.ndarray,
    cfg: AnnConfig,
    eval_ids: list[str] | None = None,
) -> list[DeconFlag]:
    """Pool items whose nearest labelled eval/test neighbour has ``cos >= cfg.decon_min_cos``.

    Returns one flag per (pool, eval) pair above threshold, with a reason; nothing is dropped
    here, the caller withholds flagged items and reports the reason. Sorted, deterministic.
    """
    index = build_index(cfg, evalset)
    out: list[DeconFlag] = []
    for lo, q in zip(range(0, len(pool), cfg.batch), batches(pool, cfg.batch), strict=True):
        vals, ids = index.query(q, cfg.decon_k)
        a, b, c = _pairs(np.arange(lo, lo + len(q)), vals, ids, cfg.decon_min_cos, False)
        for p, e, s in zip(a.tolist(), b.tolist(), c.tolist(), strict=True):
            en = eval_ids[e] if eval_ids else str(e)
            out.append(
                DeconFlag(p, e, float(s), f"decon: near-duplicate of eval/test {en} (cos={s:.3f})")
            )
    return sorted(out, key=lambda f: (f.pool_idx, -f.cos, f.eval_idx))


def recall_at_k(approx_ids: np.ndarray, exact_ids: np.ndarray) -> float:
    hit = sum(
        len(set(a[a >= 0]) & set(e[e >= 0])) for a, e in zip(approx_ids, exact_ids, strict=True)
    )
    tot = sum(int((e >= 0).sum()) for e in exact_ids)
    return hit / max(tot, 1)


__all__ = (
    "AnnConfig",
    "AnnError",
    "AnnIndex",
    "DeconFlag",
    "build_index",
    "decon_flags",
    "make_index",
    "recall_at_k",
    "self_pairs",
)
