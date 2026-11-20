"""Deterministic P5 top-up sample (ROADMAP C.5): extra audit rows drawn from NEW release rows only.

An extend release adds rows to a pool whose earlier audits cover the pinned rows. When a source's
audited sample falls short of the 1 % rule, the top-up draws more rows from the rows new in this
release (kept) plus a proportional dropped group. Everything derives from the topup seed, the
release's new shards and the pool table, so the published provenance is reproducible.
"""

from __future__ import annotations

import random
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pyarrow.parquet as pq

from .audit_pool import DROPPED, KEPT, is_privacy_drop

# Drops that are not image-content judgements are never top-up candidates (r51a).
EXCLUDED_DROP_PREFIXES = ("allotment", "cap_", "pangaea")


@dataclass(frozen=True)
class TopupSpec:
    source: str
    n_kept: int
    n_dropped: int
    drop_path_prefix: str = (
        ""  # comma-separated prefixes restricting dropped candidates by image path
    )

    def as_dict(self) -> dict[str, Any]:
        return {
            "source": self.source,
            "n_kept": self.n_kept,
            "n_dropped": self.n_dropped,
            "drop_path_prefix": self.drop_path_prefix,
        }


def parse_spec(text: str) -> TopupSpec:
    """``<source>=<n_kept>:<n_dropped>[:<drop path prefix>]``."""
    source, _, rest = text.partition("=")
    parts = rest.split(":", 2)
    if not source or len(parts) < 2 or not (parts[0].isdigit() and parts[1].isdigit()):
        raise ValueError(
            f"top-up spec must be <source>=<n_kept>:<n_dropped>[:<prefix>], got {text!r}"
        )
    return TopupSpec(source, int(parts[0]), int(parts[1]), parts[2] if len(parts) > 2 else "")


def new_release_ids(release_dir: Path, shard_tag: str) -> set[str]:
    """image_sha256 of every row in the NEW shards of a release (``train-<shard_tag>-*``).

    Shards pinned from earlier releases sit in the same directory under their own tag."""
    files = sorted(f for f in release_dir.rglob(f"train-{shard_tag}-*") if f.is_file())
    if not files:
        raise ValueError(f"no train-{shard_tag}-* shards under {release_dir}")
    ids: set[str] = set()
    for f in files:
        ids.update(pq.read_table(f, columns=["image_sha256"]).column("image_sha256").to_pylist())
    return ids


def image_resolver(
    pool_dir: Path, source: str, image_roots: Sequence[Path]
) -> Callable[[Mapping[str, Any]], bool]:
    """True when the row's image is under an image root (``<root>/images/<source>/ab/<sha>.jpg``).

    Without image roots the pool dir's own ``image_path`` is used. Roots take precedence: a source
    whose tranche images live outside the pool dir is judged by those files only (r51a)."""

    def has_image(row: Mapping[str, Any]) -> bool:
        rel = row.get("image_path")
        if not rel:
            return False
        if not image_roots:
            return (pool_dir / str(rel)).is_file()
        sha = str(row["image_sha256"])
        return any((r / "images" / source / sha[:2] / f"{sha}.jpg").is_file() for r in image_roots)

    return has_image


def candidate_ids(
    rows: Sequence[Mapping[str, Any]],
    spec: TopupSpec,
    has_image: Callable[[Mapping[str, Any]], bool],
) -> list[str]:
    """Sorted image_sha256 of the dropped rows the sampler may draw (same filter as the sample)."""
    return sorted(
        str(r["image_sha256"])
        for r in rows
        if r.get("source_id") == spec.source and _is_candidate(r, spec) and has_image(r)
    )


def _is_candidate(r: Mapping[str, Any], spec: TopupSpec) -> bool:
    reason = r.get("excluded_reason") or ""
    return bool(
        reason
        and not is_privacy_drop(reason)
        and not str(reason).startswith(EXCLUDED_DROP_PREFIXES)
        and str(r.get("image_path") or "").startswith(tuple(spec.drop_path_prefix.split(",")))
    )


def write_candidates(path: Path, ids: Sequence[str]) -> None:
    """Record the candidate list (one sha per line) so sampling needs no files."""
    path.write_text("".join(f"{i}\n" for i in sorted(ids)))


def recorded_resolver(path: Path) -> Callable[[Mapping[str, Any]], bool]:
    """``has_image`` replacement: membership in a recorded candidate list."""
    ids = {ln.strip() for ln in path.read_text().splitlines() if ln.strip()}
    return lambda row: str(row["image_sha256"]) in ids


def _entry(group: str, r: Mapping[str, Any], source: str) -> dict[str, Any]:
    return {
        "group": group,
        "item_id": str(r["image_sha256"]),
        "source_id": source,
        "region": r.get("region") or "",
        "session": r.get("split_group") or "",
        "relative_path": str(r.get("image_path") or ""),
        "excluded_reason": r.get("excluded_reason") or "",
        "verdict": "",
    }


def topup_sample(
    rows: Sequence[Mapping[str, Any]],
    new_ids: set[str],
    spec: TopupSpec,
    seed: int,
    has_image: Callable[[Mapping[str, Any]], bool],
) -> list[dict[str, Any]]:
    """Kept rows (new in the release) then dropped rows; rng ``Random(f"{seed}:{source}")``."""
    src = spec.source
    mine = [r for r in rows if r.get("source_id") == src]
    kept = sorted(
        str(r["image_sha256"])
        for r in mine
        if not (r.get("excluded_reason") or "") and str(r["image_sha256"]) in new_ids
    )
    by_sha = {str(r["image_sha256"]): r for r in mine}
    rng = random.Random(f"{seed}:{src}")
    if spec.n_kept > len(kept) or spec.n_dropped < 0:
        raise ValueError(f"{src}: top-up wants {spec.n_kept} kept of {len(kept)} new rows")
    out = [_entry(KEPT, by_sha[s], src) for s in rng.sample(kept, spec.n_kept)]
    cand = sorted(
        (r for r in mine if _is_candidate(r, spec) and has_image(r)),
        key=lambda r: str(r["image_sha256"]),
    )
    if spec.n_dropped > len(cand):
        raise ValueError(f"{src}: top-up wants {spec.n_dropped} dropped of {len(cand)} candidates")
    return out + [_entry(DROPPED, r, src) for r in rng.sample(cand, spec.n_dropped)]
