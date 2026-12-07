"""Tranches of the v1.5.0 growth (mds-pool r47): chain a fetch directory, gate on retention, merge
tranches into the next pool directory under the allotments, free the exported images.

* :func:`chain_fetch_dir` turns a ``pool fetch --out`` directory into ``pool.parquet`` +
  ``pool-emb.npy`` (row-aligned) + ``privacy.parquet``: cascade, SSCD, pinned dedup + decon,
  privacy. No caps here.
* :func:`retention` = rows kept / rows fetched (the sweet pilot gate).
* :func:`merge_pool` = previous pool dir (pinned: its kept rows) + tranches -> new pool dir:
  allotments, then the pinned caps. Rows over an allotment or cap stay in the table, unselected.
* :func:`prune_exported_images` deletes the stored image of a row only when the released shard
  holds the very same bytes."""

from __future__ import annotations

import hashlib
import json
import shutil
from collections import Counter
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from .gates.pool_caps import CAP_REGION, CAP_SOURCE, apply_caps, retained
from .gates.pool_config import PoolConfig
from .pool_allot import (
    ALLOT_REGION,
    ALLOT_SOURCE,
    apply_allotments,
    project_allotments,
    write_allotments,
)
from .pool_imos_p67 import merge_privacy, updated_context
from .pool_pinned import pinned_dedup, pinned_reference


def chain_fetch_dir(
    d: Path,
    metadata: Sequence[Path],
    ref_dir: Path,
    extra_ref: Sequence[np.ndarray] = (),
    limit: int | None = None,
) -> dict[str, Any]:
    """Stages after a ``pool fetch`` into ``d``; writes ``d/pool.parquet``, ``pool-emb.npy``,
    ``privacy.parquet``. ``limit`` chains only the first N fetched rows (smoke test)."""
    from .curate.config import load_curation_config
    from .pool_assemble import build_rows, find_table, read_table_rows
    from .pool_embed import sscd_embed_fn
    from .pool_privacy import run_privacy_stage
    from .pool_stages import run_cascade_stage
    from .registry import Registry

    status: list[dict[str, Any]] = []
    for f in sorted(d.glob("fetch-status-*.jsonl")):
        status += [json.loads(x) for x in f.read_text().splitlines() if x.strip()]
    status = [r for r in status if r["status"] == "fetched"][:limit]
    tables = {
        s: read_table_rows(
            find_table(s, metadata), [r["item_id"] for r in status if r["source_id"] == s]
        )
        for s in sorted({r["source_id"] for r in status})
    }
    pol = d / "harvest-policy.json"
    policy = (
        {r["host"]: r for r in json.loads(pol.read_text()).get("rows", [])} if pol.is_file() else {}
    )
    rows = build_rows(status, tables, Registry.load(), policy)
    ref, _ = pinned_reference(ref_dir, extra_ref)
    W = Path.home() / ".cache/marinedata/weights"
    rows = run_cascade_stage(rows, d, load_curation_config(None).cascade)
    ev = sorted((Path.home() / ".cache/marinedata/coralscapes/images").glob("*.png"))
    rows, emb, n_decon = pinned_dedup(
        rows, d, sscd_embed_fn(W / "sscd_disc_mixup.torchscript.pt"), ev, ref
    )
    rows, scanned, _ = run_privacy_stage(rows, d, W / "face_detection_yunet_2023mar.onnx", W, False)
    pq.write_table(pa.Table.from_pylist(rows), d / "pool.parquet", compression="zstd")
    np.save(d / "pool-emb.npy", emb)
    stats = {
        "fetched": len(rows),
        **retention(rows),
        "decon_flags": n_decon,
        "privacy_scanned": scanned,
    }
    (d / "chain-stats.json").write_text(json.dumps(stats, indent=1, sort_keys=True))
    return stats


def retention(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    fetched = [r for r in rows if r.get("status") == "fetched"]
    kept = [r for r in fetched if retained(r)]
    why = Counter(str(r["excluded_reason"]).split(":")[0] for r in fetched if not retained(r))
    return {
        "fetched_rows": len(fetched),
        "kept_rows": len(kept),
        "retention": round(len(kept) / len(fetched), 4) if fetched else 0.0,
        "excluded": dict(sorted(why.items())),
    }


def sweet_gate(pool_parquet: Path, out: Path, threshold: float = 0.20) -> dict[str, Any]:
    """Write ``sweet-gate.json``: marginal retention of the pilot and the go / stop decision."""
    stats = retention(pq.read_table(pool_parquet).to_pylist())
    doc = {
        **stats,
        "threshold": threshold,
        "decision": "go" if stats["retention"] >= threshold else "stop",
    }
    out.write_text(json.dumps(doc, indent=1, sort_keys=True))
    return doc


def _expected(
    base_rows: Sequence[Mapping[str, Any]],
    tranche_rows: Sequence[Mapping[str, Any]],
    expect: Sequence[tuple[str, int, float]],
) -> dict[tuple[str, str], int]:
    """Candidates still to come per (source, region): (candidates - already fetched) x retention,
    split over the regions the source has in the base table."""
    out: dict[tuple[str, str], int] = {}
    for source, candidates, ret in expect:
        regions = Counter(r["region"] for r in base_rows if r["source_id"] == source)
        have = sum(1 for r in tranche_rows if r["source_id"] == source)
        left = max(candidates - have, 0) * ret
        total = sum(regions.values())
        for region, n in regions.items():
            out[(source, region)] = round(left * n / total)
    return out


HELD_BACK = frozenset({ALLOT_SOURCE, ALLOT_REGION, CAP_SOURCE, CAP_REGION})


def plan_tranche(
    base_rows: Sequence[Mapping[str, Any]],
    new_rows: Sequence[Mapping[str, Any]],
    expect: Sequence[tuple[str, int, float]] = (),
    cfg: PoolConfig | None = None,
) -> tuple[list[dict[str, Any]], frozenset[str], dict[str, Any]]:
    """Candidate set of a tranche = every accepted-but-unselected row of the earlier tranches
    (excluded only by an allotment or a cap: ``HELD_BACK``) + the new rows. Pinned rows (the
    base's kept rows) count first and are never trimmed. Returns ``(rows, pinned shas,
    allotments)``; ``rows`` = base rows (held-back ones re-opened) + new rows, in that order.
    Shared by :func:`merge_pool` and the projection script."""
    cfg = cfg or PoolConfig()
    pinned_rows = [r for r in base_rows if retained(r)]
    pinned = frozenset(r["image_sha256"] for r in pinned_rows)
    rows = [
        {**r, "excluded_reason": None} if r.get("excluded_reason") in HELD_BACK else dict(r)
        for r in base_rows
    ]
    rows.extend(dict(r) for r in new_rows)
    known = Counter(
        (r["source_id"], r["region"])
        for r in rows
        if retained(r) and r["image_sha256"] not in pinned
    )
    projected = {**_expected(base_rows, new_rows, expect)}
    for key, n in known.items():
        projected[key] = projected.get(key, 0) + n
    return rows, pinned, project_allotments(pinned_rows, projected, cfg)


def merge_pool(
    base: Path,
    tranches: Sequence[tuple[str, Path]],
    out: Path,
    expect: Sequence[tuple[str, int, float]] = (),
    cfg: PoolConfig | None = None,
) -> dict[str, Any]:
    """``base`` (pinned: its kept rows) + ``tranches`` [(name, dir)] -> pool dir ``out``."""
    cfg = cfg or PoolConfig()
    bt = pq.read_table(base / "pool.parquet")
    base_rows, base_emb = bt.to_pylist(), np.load(base / "pool-emb.npy")
    if len(base_rows) != len(base_emb):
        raise ValueError(f"{base}: {len(base_rows)} rows vs {len(base_emb)} embeddings")
    seen, new_rows, new_emb = set(r["image_sha256"] for r in base_rows), [], []
    for name, d in tranches:
        rows, emb = pq.read_table(d / "pool.parquet").to_pylist(), np.load(d / "pool-emb.npy")
        if len(rows) != len(emb):
            raise ValueError(f"{d}: {len(rows)} rows vs {len(emb)} embeddings")
        for r, e in zip(rows, emb, strict=True):
            if r["image_sha256"] in seen:
                continue
            seen.add(r["image_sha256"])
            path = str(r["image_path"]).removeprefix("images/")
            new_rows.append({**r, "image_path": f"images/{name}/{path}", "_tranche": name})
            new_emb.append(e)
    rows, pinned, allot = plan_tranche(base_rows, new_rows, expect, cfg)
    capped = apply_caps(apply_allotments(rows, allot, pinned, cfg.seed), cfg, pinned)
    final = [{k: v for k, v in r.items() if k != "_tranche"} for r in capped]
    out.mkdir(parents=True, exist_ok=True)
    pq.write_table(
        pa.Table.from_pylist(final, schema=bt.schema), out / "pool.parquet", compression="zstd"
    )
    emb = np.vstack([base_emb, *([np.asarray(new_emb, np.float32)] if new_emb else [])])
    np.save(out / "pool-emb.npy", emb)
    for fn in ("eval-emb.npy", "harvest-policy.json", "lowvis-rule.json", "plan.yaml"):
        if (base / fn).exists():
            shutil.copy2(base / fn, out / fn)
    for sub in ("audits", "audit"):
        if (base / sub).is_dir() and not (out / sub).exists():
            shutil.copytree(base / sub, out / sub, symlinks=True)
    images = out / "images"
    images.mkdir(exist_ok=True)
    for link in sorted((base / "images").iterdir()):
        if not (images / link.name).is_symlink():
            (images / link.name).symlink_to(link.resolve())
    for name, d in tranches:
        if not (images / name).is_symlink():
            (images / name).symlink_to((d / "images").resolve())
    shutil.copy2(base / "privacy.parquet", out / "privacy.parquet")
    scanned = None
    for _, d in tranches:
        scanned = merge_privacy(
            out / "privacy.parquet", d / "privacy.parquet", out / "privacy.parquet"
        )
    ctx = json.loads((base / "pool-context.json").read_text())
    note = (
        f"mds-pool r47: {', '.join(n for n, _ in tranches) or 'no tranche'} merged under allotments"
    )
    n_scanned = scanned if scanned is not None else ctx.get("privacy_scanned")
    (out / "pool-context.json").write_text(
        json.dumps(updated_context(ctx, final, n_scanned, note), indent=1, sort_keys=True)
    )
    allot["tranches"] = [n for n, _ in tranches]
    write_allotments(out / "allotments.json", allot)
    kept = [r for r in final if retained(r)]
    new_kept = [r for r in final if retained(r) and r["image_sha256"] not in pinned]
    return {
        "rows": len(final),
        "kept": len(kept),
        "new_kept": len(new_kept),
        "new_by_reason": dict(
            sorted(
                Counter(
                    str(r["excluded_reason"] or "kept") for r in capped if r.get("_tranche")
                ).items()
            )
        ),
        "kept_by_source": dict(sorted(Counter(r["source_id"] for r in kept).items())),
        "kept_by_region": dict(sorted(Counter(r["region"] for r in kept).items())),
        "allotments": allot,
    }


def prune_exported_images(
    pool: Path, tranches: Sequence[tuple[str, Path]], shard_dir: Path
) -> dict[str, int]:
    """Delete the stored image of every kept tranche row found, byte for byte, in the shards of
    ``shard_dir``. A row whose shard bytes differ from the file (or are absent) keeps its file."""
    rows = {
        r["image_sha256"]: r
        for r in pq.read_table(pool / "pool.parquet").to_pylist()
        if retained(r)
    }
    roots = {name: d for name, d in tranches}
    deleted = kept_file = refused = 0
    for d in roots.values():
        if (d / "images").is_symlink():
            raise ValueError(f"{d / 'images'}: tranche image dir is a symlink; prune refuses")
    own = {name: (d / "images").resolve() for name, d in roots.items()}
    for shard in sorted(shard_dir.glob("**/*.parquet")):
        if not {"image_sha256", "image"} <= set(pq.read_schema(shard).names):
            continue  # data/sources/*.parquet and other tables carry no pixels
        t = pq.read_table(shard, columns=["image_sha256", "image"])
        for sha, img in zip(
            t.column("image_sha256").to_pylist(), t.column("image").to_pylist(), strict=True
        ):
            r = rows.get(sha)
            if r is None or not img or not img.get("bytes"):
                continue
            parts = str(r["image_path"]).split("/", 2)  # images / <tranche> / <rest>
            if len(parts) < 3 or parts[1] not in roots:
                continue
            f = roots[parts[1]] / "images" / parts[2]
            if not f.resolve().is_relative_to(own[parts[1]]):
                refused += 1  # resolves outside this tranche's own image dir
                continue
            if (
                f.is_file()
                and hashlib.sha256(img["bytes"]).hexdigest()
                == hashlib.sha256(f.read_bytes()).hexdigest()
            ):
                f.unlink()
                deleted += 1
            else:
                kept_file += 1
    return {
        "deleted": deleted,
        "kept_mismatch_or_missing": kept_file,
        "refused_outside": refused,
    }
