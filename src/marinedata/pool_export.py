"""``pretrain-pool`` Hugging Face config + ``ATTRIBUTION.parquet`` (ROADMAP A.3, D.5).

Input: a fetched pool directory (the layout of :mod:`marinedata.gates.pool_load`: ``pool.parquet``
or ``pool.jsonl``) where each row names its image bytes in ``image_path`` (relative to the
directory; default ``images/<image_sha256>`` + a known extension). Output, written under a local
``out_dir`` only (no upload)::

    data/pretrain-pool/train-NNNNN-of-MMMMM.parquet   embedded ``Image`` bytes, ~500 MB shards
    ATTRIBUTION.parquet                               one row per source and per upstream DOI
    ATTRIBUTION.md                                    the card's attribution table
    CARD_SECTION.md                                   card attribution section (from the parquet)
    POOL_EXPORT.json                                  counts and per-reason skipped rows

Gates raise: a row whose tier is not in ``registry/pool.yaml: allow_tiers`` (D9, default T0/T1)
aborts the build; a source or record without creator / licence / URL aborts it. A row is skipped
only with a reason (``selected`` false, ``excluded_reason``), and every skip is counted."""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .gates.pool_config import PoolConfig, load_pool_config
from .gates.pool_load import PoolLoadError, read_rows
from .hf_parquet import IMAGE, ConfigSpec, ExportRow, plan_config, write_shard
from .licence_class import licence_class_of
from .metadata_release import _generalize
from .pool_export_reuse import PoolReuseError
from .pool_qc_card import qc_section

CONFIG_ID = "pretrain-pool"
SPLIT = "train"
IMAGE_SUFFIXES = (".jpg", ".jpeg", ".png", ".webp", ".tif", ".tiff")

COLUMNS: tuple[tuple[str, str], ...] = (
    ("id", "string"),
    ("source_id", "string"),
    ("region", "string"),
    ("image", IMAGE),
    ("width", "int64"),
    ("height", "int64"),
    ("image_sha256", "string"),
    ("license", "string"),
    ("licence_class", "string"),
    ("licence_tier", "string"),
    ("licence_url", "string"),
    ("attribution", "string"),
    ("attribution_creator", "string"),
    ("attribution_title", "string"),
    ("attribution_year", "int64"),
    ("attribution_doi", "string"),
    ("attribution_url", "string"),
    ("lat", "double"),
    ("lon", "double"),
    ("location_generalised", "bool"),
    ("capture_date", "string"),
    ("download_host", "string"),
    ("split_group", "string"),
    ("curation_reasons", "string"),
)
SPEC = ConfigSpec(
    CONFIG_ID, COLUMNS, "Unlabeled, licence-filtered (T0/T1) imagery for self-supervised use."
)

ATTRIBUTION_FIELDS = ("creator", "licence_id", "licence_url", "url")


class PoolExportError(RuntimeError):
    """The pool must not be exported (tier, missing attribution, missing bytes, empty)."""


@dataclass(frozen=True)
class ExportResult:
    out_dir: Path
    n_rows: int
    shards: tuple[Path, ...]
    attribution: Path
    skipped: Mapping[str, int]


def _blank(v: object) -> bool:
    return v is None or (isinstance(v, str) and not v.strip())


def _text(v: object) -> str | None:
    return None if _blank(v) else str(v).strip()


def check_tiers(rows: Sequence[Mapping[str, Any]], cfg: PoolConfig) -> None:
    """D9: raise on the first rows whose tier is not allowed (never filter)."""
    bad = [r for r in rows if r.get("tier") not in cfg.allow_tiers]
    if bad:
        shown = ", ".join(f"{r.get('image_sha256')}:{r.get('tier')}" for r in bad[:5])
        raise PoolExportError(
            f"{len(bad)} row(s) with tier outside {list(cfg.allow_tiers)} (D9): {shown}"
        )


def _skip_reason(row: Mapping[str, Any]) -> str | None:
    if row.get("selected") is False:
        return "not-selected"
    if not _blank(row.get("excluded_reason")):
        return "excluded:" + str(row["excluded_reason"]).split(":")[0]
    return None


def _locate(pool_dir: Path, row: Mapping[str, Any]) -> Path:
    sha = str(row["image_sha256"])
    if not _blank(row.get("image_path")):
        path = pool_dir / str(row["image_path"])
        if path.is_file():
            return path
        raise PoolExportError(f"{sha}: image_path {row['image_path']} not found")
    for suffix in IMAGE_SUFFIXES:
        path = pool_dir / "images" / f"{sha}{suffix}"
        if path.is_file():
            return path
    raise PoolExportError(f"{sha}: no image file in {pool_dir / 'images'}")


def _size(row: Mapping[str, Any], path: Path) -> tuple[int, int]:
    if row.get("width") and row.get("height"):
        return int(row["width"]), int(row["height"])
    from PIL import Image

    with Image.open(path) as im:
        return im.size


def _reasons(v: object) -> str:
    if isinstance(v, (list, tuple)):
        return "; ".join(str(x) for x in v)
    return "" if v is None else str(v)


def export_row(pool_dir: Path, row: Mapping[str, Any]) -> ExportRow:
    sha = str(row["image_sha256"])
    path = _locate(pool_dir, row)
    if hashlib.sha256(path.read_bytes()).hexdigest() != sha:
        raise PoolExportError(f"{sha}: image bytes do not hash to image_sha256")
    width, height = _size(row, path)
    lat, lon = row.get("lat"), row.get("lon")
    # fail-closed: a position with no location_sensitive flag is generalised
    sensitive = bool(row.get("location_sensitive", True))
    lat, lon, generalised = _generalize(lat, lon, sensitive)
    values = {
        "id": _text(row.get("id")) or sha[:16],
        "source_id": row["source_id"],
        "region": row["region"],
        "width": width,
        "height": height,
        "image_sha256": sha,
        "license": row["license"],
        "licence_class": licence_class_of(row["license"]),
        "licence_tier": row["tier"],
        "licence_url": row["license_url"],
        "attribution": row["attribution"],
        "attribution_creator": _text(row.get("creator")),
        "attribution_title": _text(row.get("title")),
        "attribution_year": int(row["year"]) if row.get("year") else None,
        "attribution_doi": _text(row.get("doi")),
        "attribution_url": _text(row.get("upstream_url")),
        "lat": lat,
        "lon": lon,
        "location_generalised": generalised,
        "capture_date": _text(row.get("capture_date")),
        "download_host": _text(row.get("download_host")),
        "split_group": _text(row.get("split_group")),
        "curation_reasons": _reasons(row.get("curation_reasons")),
    }
    return ExportRow(values, file=path, file_path=path.name, file_bytes=path.stat().st_size)


def attribution_rows(
    exported: Sequence[ExportRow], sources: Mapping[str, Mapping[str, Any]] | None = None
) -> list[dict[str, Any]]:
    """One ``record`` row per (source, DOI) and one ``source`` row per source; raises when a row
    lacks creator, licence id, licence URL or URL. ``sources`` maps source_id to the source-level
    ``creator`` / ``title`` / ``url`` (default: the first record's values). A source whose single
    record already carries the same creator gets no ``source`` row (it would duplicate it).
    Sorted, deterministic."""
    sources = sources or {}
    groups: dict[tuple[str, str, str], list[dict]] = {}
    for r in exported:
        v = r.values
        groups.setdefault((v["source_id"], "source", ""), []).append(v)
        if v["attribution_doi"]:
            groups.setdefault((v["source_id"], "record", v["attribution_doi"]), []).append(v)
    records_of = Counter(s for (s, kind, _d) in groups if kind == "record")
    out = []
    for (source, kind, doi), vals in sorted(groups.items()):
        first = vals[0]
        info = sources.get(source, {}) if kind == "source" else {}
        creator = info.get("creator") or first["attribution_creator"]
        if kind == "source" and records_of[source] == 1:
            only = next(v for (s, k, _d), v in groups.items() if s == source and k == "record")[0]
            if only["attribution_creator"] == creator:
                continue
        row = {
            "source_id": source,
            "kind": kind,
            "doi": doi,
            "creator": creator,
            "title": info.get("title") or first["attribution_title"],
            "year": None if kind == "source" else first.get("attribution_year"),
            "licence_id": first["license"],
            "licence_url": first["licence_url"],
            "url": info.get("url")
            or first["attribution_url"]
            or (f"https://doi.org/{doi}" if doi else None),
            "attribution": first["attribution"],
            "n_images": len(vals),
        }
        missing = [f for f in ATTRIBUTION_FIELDS if _blank(row.get(f))]
        if missing:
            raise PoolExportError(f"attribution {source}/{kind}/{doi}: null {missing}")
        out.append(row)
    return out


def attribution_markdown(rows: Sequence[Mapping[str, Any]]) -> str:
    lines = [
        "| Source | Record | Creator | Licence | Images |",
        "|---|---|---|---|---:|",
    ]
    for r in rows:
        record = (
            f"[{r['doi']}]({r['url']})" if r["kind"] == "record" else f"[{r['url']}]({r['url']})"
        )
        lines.append(
            f"| {r['source_id']} | {record} | {r['creator']} | "
            f"[{r['licence_id']}]({r['licence_url']}) | {r['n_images']} |"
        )
    return "\n".join(lines) + "\n"


def card_section(attribution_parquet: Path) -> str:
    """The pretrain-pool dataset-card section, rendered FROM ``ATTRIBUTION.parquet`` (the single
    source of truth, so the card cannot drift from the table shipped next to it)."""
    import pyarrow.parquet as pq

    rows = pq.read_table(attribution_parquet).to_pylist()
    sources = sorted({r["source_id"] for r in rows})
    n_records = len(rows)  # every row of ATTRIBUTION.parquet: a DOI record or a source entry
    head = (
        "## Attribution (pretrain-pool)\n\n"
        f"Every image keeps its creator, licence and upstream record. {len(sources)} source(s), "
        f"{n_records} upstream record(s). The same table ships as `ATTRIBUTION.parquet`.\n\n"
    )
    return head + attribution_markdown(rows)


def write_attribution(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    import pyarrow as pa
    import pyarrow.parquet as pq

    cols = list(rows[0]) if rows else []
    pq.write_table(pa.table({c: [r[c] for r in rows] for c in cols}), path)


def _write_release(
    pool_dir: Path,
    out_dir: Path,
    release_id: str,
    exported: Sequence[ExportRow],
    keep: Sequence[Mapping[str, Any]],
    shards: Sequence[Path],
    attr_path: Path,
    stubbed: Mapping[str, Mapping[str, Any]] | None = None,
) -> None:
    """RELEASE.json + README.md (the publish gates read them): see :mod:`.pool_release`."""
    import pyarrow.parquet as pq

    from .curate.pool_plan import load_plan
    from .pool_lock import write_pool_lock
    from .pool_release import (
        _load_registry,
        derive_flavour,
        lock_sources,
        write_readme,
        write_release_json,
    )
    from .release_lock import lock_sha256

    stubbed = stubbed or {}
    values = [e.values for e in exported]
    licences = {v["source_id"]: v["license"] for v in values}
    flavour = derive_flavour(licences)
    plan_file = pool_dir / "plan.yaml"
    plan = load_plan(plan_file) if plan_file.is_file() else None
    sources = lock_sources(values, keep, _load_registry())
    lock = write_pool_lock(
        out_dir,
        release_id=release_id,
        flavour=flavour,
        config=CONFIG_ID,
        plan_file=plan_file,
        pool_parquet=next(
            (f for f in (pool_dir / "pool.parquet", pool_dir / "pool.jsonl") if f.is_file()), None
        ),
        shards=shards,
        sources=sources,
        extra_shards={n: str(p["sha256"]) for n, p in stubbed.items()},
    )
    write_release_json(
        out_dir,
        release_id=release_id,
        flavour=flavour,
        sources=sources,
        rows=len(values),
        plan=plan,
        lock_sha256=lock_sha256(lock),
    )
    attribution: dict[str, str] = {}
    for r in sorted(pq.read_table(attr_path).to_pylist(), key=lambda r: r["kind"] != "source"):
        attribution.setdefault(r["source_id"], r["attribution"])
    write_readme(
        out_dir,
        flavour=flavour,
        rows=len(values),
        shards=shards,
        sources=sources,
        attribution=attribution,
        stub_bytes=sum(int(p["bytes"]) for p in stubbed.values()),
    )


def _write_sources(
    out_dir: Path, release_id: str, exported: Sequence[ExportRow], keep: Sequence[Mapping[str, Any]]
) -> None:
    """``data/sources/train-<tag>-00000-of-00001.parquet``: the pool sources (extend mode)."""
    from .pool_export_reuse import release_tag
    from .pool_release import _load_registry, lock_sources
    from .pool_sources_table import (
        declare_sources_config,
        sources_table_rows,
        write_sources_table,
    )

    registry, values = _load_registry(), [e.values for e in exported]
    rows = sources_table_rows(registry, values, lock_sources(values, keep, registry))
    write_sources_table(out_dir, release_tag(release_id), rows)
    declare_sources_config(out_dir, len(rows))


def build_pool_config(
    pool_dir: Path | str,
    out_dir: Path | str,
    cfg: PoolConfig | None = None,
    release_id: str = "pool",
    reuse_dir: Path | str | None = None,
    hub_verify: Any = None,
    refresh: bool = False,
) -> ExportResult:
    """Export the selected rows. With ``reuse_dir`` (a previous release dir) the previous shards
    are hardlinked unchanged and only the new rows are exported (see :mod:`.pool_export_reuse`).
    ``refresh`` lets a reuse build add no row: every shard is kept and only the provenance (card
    section, attribution, lock, sources) is written again, e.g. after a P5 audit was ingested."""
    pool_dir, out_dir = Path(pool_dir), Path(out_dir)
    cfg = cfg or load_pool_config()
    rows = read_rows(pool_dir)
    check_tiers(rows, cfg)
    skipped: Counter[str] = Counter()
    keep = []
    for r in rows:
        reason = _skip_reason(r)
        if reason:
            skipped[reason] += 1
        else:
            keep.append(r)
    if not keep:
        raise PoolExportError("no selected rows to export")
    prev = None
    todo = keep
    if reuse_dir is not None:
        from .pool_export_reuse import load_previous, split_selection

        prev = load_previous(reuse_dir, hub_verify)
        todo = split_selection(keep, prev)
        if not todo and not refresh:
            raise PoolExportError(
                "reuse build: the selection has no row beyond the previous release"
            )
    fresh = [export_row(pool_dir, r) for r in sorted(todo, key=lambda r: r["image_sha256"])]
    exported = (
        fresh
        if prev is None
        else sorted([*prev.rows, *fresh], key=lambda e: e.values["image_sha256"])
    )
    infos: dict[str, dict[str, Any]] = {}
    for r in keep:
        infos.setdefault(
            r["source_id"],
            {
                "creator": _text(r.get("source_creator")),
                "title": _text(r.get("source_title")),
                "url": _text(r.get("source_url")),
            },
        )
    attribution = attribution_rows(exported, infos)
    plans = [(p.name, p) for p in plan_config(SPEC, {SPLIT: fresh})]
    shards = []
    if prev is not None:
        from .pool_export_reuse import link_previous, release_tag, rename_new

        shards = link_previous(prev, out_dir)
        tag = release_tag(release_id)
        plans = rename_new([p for _n, p in plans], tag, list(prev.shards))
    for name, plan in plans:
        path = out_dir / name  # the name is already data/pretrain-pool/<shard>
        write_shard(path, SPEC, plan.rows)
        shards.append(path)
    attr_path = out_dir / "ATTRIBUTION.parquet"
    write_attribution(attr_path, attribution)
    (out_dir / "ATTRIBUTION.md").write_text(attribution_markdown(attribution))
    qc = qc_section(pool_dir, cfg) if (pool_dir / "pool-context.json").is_file() else ""
    (out_dir / "CARD_SECTION.md").write_text(card_section(attr_path) + ("\n" + qc if qc else ""))
    stubbed = prev.stubbed if prev else {}
    _write_release(pool_dir, out_dir, release_id, exported, keep, shards, attr_path, stubbed)
    if prev is not None:
        _write_sources(out_dir, release_id, exported, keep)
    report = {
        "config": CONFIG_ID,
        "rows": len(exported),
        "shards": [p.name for p in shards],
        "skipped": dict(sorted(skipped.items())),
        "sources": len({a["source_id"] for a in attribution}),
    }
    if prev is not None:
        report["reused_shards"] = sorted(prev.shards)
        report["new_shards"] = sorted(Path(n).name for n, _p in plans)
        report["new_rows"] = len(fresh)
    (out_dir / "POOL_EXPORT.json").write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    return ExportResult(out_dir, len(exported), tuple(shards), attr_path, dict(skipped))


def cmd_build_pool(args: Any) -> int:
    """``release build --configs pretrain-pool --pool-dir DIR --release ID [--out DIR]``."""
    import sys

    if not args.pool_dir:
        print("release build: --configs pretrain-pool needs --pool-dir", file=sys.stderr)
        return 1
    out = Path(args.out) / "releases" / args.release / CONFIG_ID
    try:
        result = build_pool_config(
            args.pool_dir,
            out,
            release_id=args.release,
            reuse_dir=getattr(args, "reuse_from", None),
            refresh=bool(getattr(args, "refresh_provenance", False)),
        )
    except (PoolExportError, PoolLoadError, PoolReuseError, OSError, ValueError) as exc:
        print(f"release build: {exc}", file=sys.stderr)
        return 1
    print(
        f"release build: {CONFIG_ID}: {result.n_rows} rows, {len(result.shards)} shard(s) -> {out}"
    )
    return 0
