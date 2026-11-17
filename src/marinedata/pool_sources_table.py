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


def declare_sources_config(out_dir: Path, n_rows: int) -> None:
    """Extend mode: list the ``sources`` config in the local ``RELEASE.json`` (unlabelled, no masks)
    and in the local README's ``configs:`` / ``dataset_info:``, so the release gates see the
    ``data/sources/`` folder as a declared config. Idempotent; the Hub card is merged separately."""
    import json

    out_dir = Path(out_dir)
    rel_path = out_dir / "RELEASE.json"
    rel = json.loads(rel_path.read_text())
    rel = {
        **rel,
        "configs": {**rel["configs"], "sources": {"train": n_rows}},
        "unlabelled_configs": {
            **rel.get("unlabelled_configs", {}),
            "sources": {"labels": "none", "declared_by": "extend-mode sources table"},
        },
    }
    rel_path.write_text(json.dumps(rel, indent=2, sort_keys=True) + "\n")
    card_path = out_dir / "README.md"
    card = card_path.read_text()
    if "- config_name: sources\n" in card:
        return
    cfg = (
        "- config_name: sources\n  data_files:\n  - split: train\n"
        "    path: data/sources/train-*.parquet\n"
    )
    info = f"- config_name: sources\n  splits:\n  - name: train\n    num_examples: {n_rows}\n"
    head, sep, tail = card.partition("dataset_info:\n")
    if not sep:
        raise ValueError("README.md has no dataset_info block")
    body, sep2, rest = tail.partition("\n---\n")
    card_path.write_text(head + cfg + sep + body.rstrip("\n") + "\n" + info + sep2 + rest)
