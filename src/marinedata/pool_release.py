"""RELEASE.json and README.md of the ``pretrain-pool`` release candidate.

The pool export (:mod:`marinedata.pool_export`) writes the shards, ATTRIBUTION and CARD_SECTION;
this module completes the directory so the publish gates (licence, load, card, masks) have what
they read:

* ``RELEASE.json``: ``flavour``, ``lock_sources`` (one entry per pool source: the
  :class:`~marinedata.release_lock.LockSource` fields the v1 releases carry, plus licence id, tier,
  ``tdm_signal`` and the licence evidence), ``configs`` (rows per split) and, when the pool plan
  declares ``labels: none``, ``unlabelled_configs`` (read by the masks gate);
* ``README.md``: YAML front matter whose ``configs:`` entry lists the shards, plus the card body
  (the attribution and "Curation and QC" sections, the per-source licence table).

The flavour is derived from the sources' licences: all open-compatible -> ``open``; anything else
raises (the nc flavour is a decision, not a default)."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from .flavours import flavour_spec, takedown_url
from .gates.card import size_category
from .hf_card_flavour import license_header, tail_sections, top_notice
from .licence_class import OPEN, licence_class_of
from .release_lock import LockSource

CONFIG_ID = "pretrain-pool"
SPLIT = "train"


class PoolReleaseError(RuntimeError):
    """The pool release dir cannot be completed (a licence that is not open-compatible)."""


def derive_flavour(licences: Mapping[str, str]) -> str:
    """``open`` when every source licence is open-compatible; raises with the per-source licences
    otherwise (a source that needs the nc flavour is for the maintainer to decide)."""
    bad = {s: lic for s, lic in sorted(licences.items()) if licence_class_of(lic) != OPEN}
    if bad:
        shown = "; ".join(f"{s}: {lic} ({licence_class_of(lic)})" for s, lic in bad.items())
        raise PoolReleaseError(f"not open-compatible, the pool needs another flavour: {shown}")
    return "open"


def _registry_source(registry: Any, source_id: str) -> Any | None:
    try:
        return registry.source(source_id)
    except Exception:
        return None


def _load_registry() -> Any | None:
    try:
        from .registry import Registry

        return Registry.load()
    except Exception:
        return None


def lock_sources(
    exported: Sequence[Mapping[str, Any]], pool_rows: Sequence[Mapping[str, Any]], registry: Any
) -> list[dict[str, Any]]:
    """One entry per exported source, sorted. ``root_digest`` is the sha256 over the source's sorted
    ``image_sha256`` values (the pool has no staged tree to pin); ``n_images`` the exported rows."""
    by_source: dict[str, list[str]] = {}
    for v in exported:
        by_source.setdefault(v["source_id"], []).append(v["image_sha256"])
    meta: dict[str, Mapping[str, Any]] = {}
    for r in pool_rows:
        meta.setdefault(r["source_id"], r)
    out = []
    for sid, shas in sorted(by_source.items()):
        row = meta[sid]
        src = _registry_source(registry, sid) if registry is not None else None
        base = LockSource(
            id=sid,
            version=str(src.version) if src is not None else "unversioned",
            root_digest=hashlib.sha256("\n".join(sorted(shas)).encode()).hexdigest(),
            n_images=len(shas),
            access_class=str(src.access_class.value) if src is not None else OPEN,
        ).model_dump(mode="json")
        out.append(
            {
                **base,
                "licence_id": row["license"],
                "licence_tier": row["tier"],
                "licence_url": row.get("license_url"),
                "licence_verified_on": str(row.get("license_verified_on") or ""),
                "tdm_signal": row.get("tdm_signal"),
                "evidence": (str(src.licence_evidence).strip() if src is not None else "") or None,
            }
        )
    return out


def write_release_json(
    out_dir: Path,
    *,
    release_id: str,
    flavour: str,
    sources: list[dict[str, Any]],
    rows: int,
    plan: Mapping[str, Any] | None,
    lock_sha256: str | None = None,
) -> Path:
    spec = flavour_spec(flavour)
    data: dict[str, Any] = {
        "kind": "pool",
        "release": release_id,
        "flavour": flavour,
        "repo_id": spec.repo_id,
        "takedown_url": takedown_url(),
        "configs": {CONFIG_ID: {SPLIT: rows}},
        "lock_sources": sources,
    }
    if lock_sha256:
        data["lock_sha256"] = lock_sha256
    if plan and plan.get("labels") == "none":
        data["unlabelled_configs"] = {
            CONFIG_ID: {"labels": "none", "declared_by": f"pool plan {plan.get('name')}"}
        }
    path = out_dir / "RELEASE.json"
    path.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n")
    return path


def _front_matter(flavour: str, rows: int, shard_bytes: int) -> list[str]:
    return [
        "---",
        'pretty_name: "marine-data pretrain-pool"',
        *license_header(flavour),
        "tags:",
        "- coral-reef",
        "- marine",
        "- unlabelled",
        "size_categories:",
        f"- {size_category(rows)}",
        "configs:",
        f"- config_name: {CONFIG_ID}",
        "  data_files:",
        f"  - split: {SPLIT}",
        f"    path: data/{CONFIG_ID}/{SPLIT}-*.parquet",
        "dataset_info:",
        f"- config_name: {CONFIG_ID}",
        f"  download_size: {shard_bytes}",
        "  splits:",
        f"  - name: {SPLIT}",
        f"    num_bytes: {shard_bytes}",
        f"    num_examples: {rows}",
        "---",
    ]


def write_readme(
    out_dir: Path,
    *,
    flavour: str,
    rows: int,
    shards: Sequence[Path],
    sources: Sequence[Mapping[str, Any]],
    attribution: Mapping[str, str],
    stub_bytes: int = 0,
) -> Path:
    """README.md: front matter + body. ``attribution`` maps source id -> attribution string."""
    spec = flavour_spec(flavour)
    table = [
        {"id": s["id"], "licence": s["licence_id"], "attribution": attribution.get(s["id"])}
        for s in sources
    ]
    body = [
        "# marine-data pretrain-pool",
        *top_notice(flavour, spec.repo_id),
        f"`{CONFIG_ID}`: {rows} unlabelled underwater images from {len(sources)} sources, "
        "licence-filtered (T0/T1 only) and curated. Images and attribution only; no labels or "
        "masks. This section is the pool's own part of the dataset card.",
        "",
        "```python",
        "from datasets import load_dataset",
        f'pool = load_dataset("{spec.repo_id}", "{CONFIG_ID}", split="{SPLIT}")',
        "```",
        "",
        (out_dir / "CARD_SECTION.md").read_text().rstrip(),
        *tail_sections(flavour, spec.repo_id, table, takedown_url()),
    ]
    text = "\n".join(
        [*_front_matter(flavour, rows, sum(p.stat().st_size for p in shards) + stub_bytes), *body]
    )
    path = out_dir / "README.md"
    path.write_text(text.rstrip() + "\n")
    return path
