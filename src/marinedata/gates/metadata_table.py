"""``metadata_table``: the built v1.1+ ``metadata`` table must not carry silent all-NULL columns.

The v1.2.0 table shipped with every ``q_*`` and ``meow_*`` column NULL because ``release build
--v11`` was never given the quality and MEOW inputs. This gate reads the *built* table
(``task_layers/metadata.parquet``), not resolver coverage: per ``source_id`` it applies the metadata
gate's :func:`~marinedata.gates.metadata._null_column_failures` to the real rows. A build that
declared ``--allow-null-quality`` (``V11_TABLES.json`` ``metadata_inputs``) has documented NULL
``q_*`` / ``meow_*`` columns. A build with no ``metadata`` table FAILS: a skipped check never
counts as passed."""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

from . import GateResult, finish
from .metadata import _null_column_failures

NAME = "metadata_table"
CHECKED = (
    "lat", "lon", "min_side", "q_blur", "q_clip_lo", "q_clip_hi", "q_uiqm", "q_entropy",
    "q_blank", "meow_realm", "meow_province", "meow_ecoregion", "meow_gap",
)  # fmt: skip
"""The columns whose all-NULL state means a skipped input (other columns are null by nature:
``privacy_flag``, ``quality_flags``, ``face_score``...)."""
_DOCUMENTED = ("min_side", "q_", "meow_")


def _declared_null(build: Path) -> bool:
    path = build / "task_layers" / "V11_TABLES.json"
    if not path.is_file():
        return False
    return bool(json.loads(path.read_text()).get("metadata_inputs", {}).get("allow_null_quality"))


def run_metadata_table_gate(build: Path) -> GateResult:
    from ..hf_export_v11 import read_table

    rows = read_table(build, "metadata")
    if not rows:
        return finish(  # as G1 join: absent never passes
            NAME,
            {"rows": 0, "table_present": 0},
            ["no task_layers/metadata.parquet (or it has no rows): the NULL check cannot run"],
        )
    by_source: dict[str, list[dict]] = defaultdict(list)
    for row in rows:
        by_source[str(row.get("source_id"))].append(row)
    declared = _declared_null(build)
    failures: list[str] = []
    for sid, group in sorted(by_source.items()):
        names = {c for r in group for c in r if c in CHECKED}
        cols = {c: {"non_null": sum(r.get(c) is not None for r in group)} for c in sorted(names)}
        found = _null_column_failures(sid, cols, len(group))
        if declared:  # --allow-null-quality: documented, so recorded not failed
            found = [f for f in found if not any(f"'{d}" in f for d in _DOCUMENTED)
                     and "no MEOW" not in f]  # fmt: skip
        failures += found
    return finish(
        NAME,
        {"rows": len(rows), "sources": len(by_source), "allow_null_quality": int(declared)},
        failures,
    )
