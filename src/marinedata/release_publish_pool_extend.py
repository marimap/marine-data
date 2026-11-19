"""The README and root croissant.json texts of an extend-mode pool publish (see
:mod:`marinedata.release_publish_extend`): built from the CURRENT Hub files, never from a local
copy, then checked before they enter the operation list."""

from __future__ import annotations

import json
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path

from .pool_card_extend import extend_card
from .pool_card_fixup import dump
from .pool_card_merge import CONFIG_ID, CardMergeError
from .pool_card_totals import _licensing_table_end, new_source_count, pool_sources
from .pool_croissant_extend import extend_croissant, extend_problems

README = "README.md"


def registry_citations(ids: Sequence[str], registry=None) -> dict[str, str]:
    """``{source id: registry citation}`` for the sources that have one."""
    if registry is None:
        from .pool_release import _load_registry

        registry = _load_registry()
    out: dict[str, str] = {}
    for sid in ids:
        try:
            cite = registry.source(sid).citation if registry is not None else None
        except Exception:
            cite = None
        if cite and str(cite).strip():
            out[sid] = " ".join(str(cite).split())
    return out


SPECS_DIR = Path(__file__).resolve().parents[2] / "registry" / "ingest-specs"


def with_attributions(
    ids: Sequence[str], cites: dict[str, str], specs_dir: Path | None = None
) -> dict[str, str]:
    """The registry citation plus the ingest spec's ``attribution`` (the provider's required
    acknowledgement, e.g. IMOS/NCRIS) for each source; a source with neither is left out."""
    import yaml

    out = dict(cites)
    for sid in ids:
        f = (specs_dir or SPECS_DIR) / f"{sid}.yaml"
        if not f.is_file():
            continue
        attr = " ".join(str((yaml.safe_load(f.read_text()) or {}).get("attribution") or "").split())
        if attr and attr not in out.get(sid, ""):
            out[sid] = f"{out[sid]} {attr}".strip() if sid in out else attr
    return out


def _sources_file(folder: Path) -> tuple[str | None, int]:
    import pyarrow.parquet as pq

    files = sorted((folder / "data" / "sources").glob("*.parquet"))
    if not files:
        return None, 0
    return f"data/sources/{files[-1].name}", pq.ParquetFile(files[-1]).metadata.num_rows


def extend_readme(
    hub_readme: str, folder: Path, release_dir: Path, tag: str, gates: Sequence[str],
    date: str | None = None, registry=None,
) -> str:  # fmt: skip
    release = json.loads((release_dir / "RELEASE.json").read_text())
    rows = release["configs"][CONFIG_ID]["train"]
    date = date or datetime.now(UTC).date().isoformat()
    section = (folder / "CARD_SECTION.md").read_text()
    ids = list(pool_sources(section))
    _, have = _licensing_table_end(hub_readme.split("\n"))
    cites = with_attributions(ids, registry_citations(ids, registry))
    # a provider-required acknowledgement (ingest spec) stays on the card for sources already on it:
    # replace_section rewrites the whole block, so a source skipped here would lose its line
    required = with_attributions(ids, {})
    ack = {s: c for s, c in cites.items() if s not in have or s in required}
    sources_file, n = _sources_file(folder)
    return extend_card(
        hub_readme, (folder / README).read_text(), section, tag, date, rows, sorted(gates),
        cites, ack, sources_file, n,
    )  # fmt: skip


def extend_croissant_text(
    hub_croissant: str, folder: Path, hub_readme: str, tag: str, date: str | None = None
) -> str:
    root = json.loads(hub_croissant)
    date = date or datetime.now(UTC).date().isoformat()
    section = (folder / "CARD_SECTION.md").read_text()
    merged = extend_croissant(
        root, json.loads((folder / "croissant.json").read_text()), tag, date,
        new_source_count(hub_readme, section),
    )  # fmt: skip
    problems = extend_problems(root, merged)
    if problems:
        raise CardMergeError("croissant refresh not additive: " + "; ".join(problems))
    return dump(merged)
