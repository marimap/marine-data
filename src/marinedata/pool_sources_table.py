"""The pool sources for the Hub ``sources`` config, as a NEW file under ``data/sources/``.

The existing ``data/sources/*.parquet`` on the Hub is never rewritten; the 5 pool sources go into
``train-<tag>-00000-of-00001.parquet`` with the same columns (``SOURCES_COLUMNS``), which the
config's ``data/sources/train-*.parquet`` pattern picks up."""

from __future__ import annotations

from collections import Counter
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from .hf_export_v11 import SOURCES_COLUMNS, _as_row, source_rows
from .hf_parquet import ConfigSpec, write_shard

CONFIG_ID = "pretrain-pool"


def sources_table_rows(
    registry: Any, values: Sequence[Mapping[str, Any]], lock_sources: Sequence[Mapping[str, Any]]
) -> list[dict[str, Any]]:
    """One row per pool source: registry facts, the exported image count, ``configs`` =
    ``pretrain-pool``; the lock's root digest wins over the registry's."""
    n = Counter(v["source_id"] for v in values)
    lock = {s["id"]: s for s in lock_sources}
    counts = {sid: {"images": k, "configs": (CONFIG_ID,)} for sid, k in n.items()}
    return source_rows(registry, sorted(n), None, lock=lock, counts=counts)  # type: ignore[arg-type]


def write_sources_table(out_dir: Path, tag: str, rows: Sequence[Mapping[str, Any]]) -> Path:
    spec = ConfigSpec("sources", SOURCES_COLUMNS)
    path = out_dir / "data" / "sources" / f"train-{tag}-00000-of-00001.parquet"
    write_shard(path, spec, [_as_row(spec, r) for r in rows])
    return path
