"""Read a pool directory for ``release gate --pool DIR``.

Layout: ``pool.parquet`` (or ``pool.jsonl``) = the selection, one row per image, with
``excluded_reason`` where a row is out; ``pool-context.json`` = ``{labelled, audits,
privacy_scanned, dedup_run, inputs_digest, eval_ids}``; ``harvest-policy.json`` (from
``marinedata harvest policy``); ``pool-emb.npy`` / ``eval-emb.npy`` for decontamination."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from .pool import PoolInputs
from .pool_audit import sheet_hashes
from .pool_config import PoolConfig, load_pool_config


class PoolLoadError(RuntimeError):
    pass


def read_rows(directory: Path) -> list[dict[str, Any]]:
    parquet, jsonl = directory / "pool.parquet", directory / "pool.jsonl"
    if parquet.is_file():
        import pyarrow.parquet as pq

        return pq.read_table(parquet).to_pylist()
    if jsonl.is_file():
        return [json.loads(line) for line in jsonl.read_text().splitlines() if line.strip()]
    raise PoolLoadError(f"no pool.parquet or pool.jsonl in {directory}")


def load_inputs(
    directory: Path, ann_config: Path | None = None, pool_cfg: PoolConfig | None = None
) -> PoolInputs:
    """``ann_config`` (an explicit dedup yaml) wins; otherwise the pool config's ``ann_backend``
    (ivf) replaces the global default backend."""
    from ..dedup.ann import AnnConfig
    from ..harvest.policy import load_rows

    ctx_path = directory / "pool-context.json"
    if not ctx_path.is_file():
        raise PoolLoadError(f"no pool-context.json in {directory}")
    ctx = json.loads(ctx_path.read_text())
    policy_path = directory / "harvest-policy.json"
    policy = (
        {h: row.verdict for h, row in load_rows(policy_path).items()}
        if policy_path.is_file()
        else {}
    )

    def emb(name: str) -> np.ndarray | None:
        p = directory / name
        return np.load(p) if p.is_file() else None

    ann = AnnConfig.from_yaml(ann_config)
    if ann_config is None:
        ann = ann.replace(backend=(pool_cfg or load_pool_config()).ann_backend)

    return PoolInputs(
        labelled=ctx.get("labelled", []),
        policy=policy,
        audits=ctx.get("audits", {}),
        audit_sheets=sheet_hashes(directory, ctx.get("audits", {})),
        privacy_scanned=ctx.get("privacy_scanned"),
        dedup_run=ctx.get("dedup_run"),
        inputs_digest=ctx.get("inputs_digest"),
        pool_emb=emb("pool-emb.npy"),
        eval_emb=emb("eval-emb.npy"),
        eval_ids=ctx.get("eval_ids"),
        ann=ann,
    )
