"""IMOS first wave drivers (r35): ``run_wave`` (fetch + stages + pool table) and ``run_select``
(plan-d selection over pool-c + imos, P5 audit sample, numbered grids, wave-summary.json).

One process; at most 4 requests/s over every GET (pool_imos_s3)."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import subprocess
import time
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from .pool_imos_manifest import Frame
from .pool_imos_pilot import LOW_VIS, SOURCE_ID, apply_low_vis, dup_vs_pool, fetch_ranked
from .pool_imos_s3 import S3Client
from .pool_imos_wave import (
    append_timing,
    outcome_counts,
    pool_table,
    seed_from_pilot,
    with_regions,
)

CAP_REASONS = ("cap_source", "cap_region", "plan_cap_source_rows")
MIN_FREE = int(30e9)
PLAN = "registry/pool-plans/plan-d.yaml"


def read_manifest(out: Path) -> list[Frame]:
    fields = Frame.__dataclass_fields__
    rows = pq.read_table(out / "manifest.parquet").to_pylist()
    return [Frame(**{k: r[k] for k in fields}) for r in sorted(rows, key=lambda r: r["rank"])]


def _lowvis_module(repo: Path) -> Any:
    spec = importlib.util.spec_from_file_location(
        "lowvis", repo / "scripts/pool_lowvis_features.py"
    )
    mod = importlib.util.module_from_spec(spec)  # type: ignore[arg-type]
    spec.loader.exec_module(mod)  # type: ignore[union-attr]
    return mod


def run_wave(out: Path, repo: Path, n: int) -> dict[str, Any]:
    from .curate.config import load_curation_config
    from .curate.pool_plan import load_plan
    from .pool_embed import sscd_embed_fn
    from .pool_fetch_resize import ResizeSpec
    from .pool_privacy import run_privacy_stage
    from .pool_stages import run_cascade_stage, run_dedup_decon

    home = Path.home()
    wave = out / "wave"
    linked = seed_from_pilot(out / "pilot", wave)
    frames = read_manifest(out)[:n]
    client = S3Client()
    t0 = time.time()
    rows = fetch_ranked(
        client, frames, wave, ResizeSpec(1024, 90), MIN_FREE, wave / "fetch-status.jsonl"
    )
    append_timing(
        wave / "fetch-timing.json",
        {"wall_s": time.time() - t0, "requests": client.requests, "wire_bytes": client.wire_bytes},
    )
    rows = with_regions(rows)
    W = home / ".cache/marinedata/weights"
    rows = run_cascade_stage(rows, wave, load_curation_config(None).cascade)
    embed = sscd_embed_fn(W / "sscd_disc_mixup.torchscript.pt")
    ev = sorted((home / ".cache/marinedata/coralscapes/images").glob("*.png"))
    rows, emb, _, n_decon = run_dedup_decon(rows, wave, "exact", ev, embed, 0.75, 0.75)
    pool_c = home / ".cache/marinedata/pool-c"
    reasons = pq.read_table(pool_c / "pool.parquet", columns=["excluded_reason"]).column(0)
    kept = np.array([not r for r in reasons.to_pylist()])
    ref = np.asarray(np.load(pool_c / "pool-emb.npy", mmap_mode="r")[kept])
    rows = dup_vs_pool(rows, emb, ref, 0.75)
    rows, scanned, _ = run_privacy_stage(
        rows, wave, W / "face_detection_yunet_2023mar.onnx", W, False
    )
    rule = load_plan(repo / PLAN)["low_visibility_rules"][SOURCE_ID]
    lv = _lowvis_module(repo)
    feats = {}
    for r in rows:
        if r["status"] == "fetched" and not r["excluded_reason"]:
            f = lv.features(str(wave / r["image_path"]))
            if f is not None:
                feats[r["image_sha256"]] = {"rms_contrast": f[0], "laplacian_var": f[1]}
    rows = apply_low_vis(rows, rule, feats)
    table = pool_table([r for r in rows if r["status"] == "fetched"])
    pq.write_table(pa.Table.from_pylist(table), wave / "pool.parquet", compression="zstd")
    fetched = [r for r in rows if r["status"] == "fetched"]
    runs = json.loads((wave / "fetch-timing.json").read_text())
    pilot_t = json.loads((out / "pilot/fetch-timing.json").read_text())
    wall = pilot_t["wall_s"] + sum(x["wall_s"] for x in runs)
    reqs = pilot_t["requests"] + sum(x["requests"] for x in runs)
    stats = {
        "frames": len(rows),
        "fetched": len(fetched),
        "pilot_images_linked": linked,
        **outcome_counts(rows),
        "decon_flags": n_decon,
        "privacy_scanned": scanned,
        "wire_gb": round(sum(r["wire_bytes"] for r in rows) / 1e9, 2),
        "stored_gb": round(sum(r["stored_bytes"] for r in rows) / 1e9, 3),
        "requests": reqs,
        "fetch_wall_s": round(wall, 1),
        "effective_req_per_s": round(reqs / wall, 2) if wall else None,
        "by_campaign": dict(sorted(Counter(r["campaign"] for r in rows).items())),
        "low_visibility_rule": rule,
    }
    (wave / "wave-stats.json").write_text(json.dumps(stats, indent=1, sort_keys=True))
    return stats


def _meta_tables(out: Path, pool_d: Path) -> list[Path]:
    """pool-c's table with its cap reasons cleared (caps are recomputed) + the imos table."""
    meta = pool_d / "meta"
    meta.mkdir(parents=True, exist_ok=True)
    cols = ["id", "source_id", "region", "lat", "lon", "split_group", "excluded_reason"]
    c = pq.read_table(Path.home() / ".cache/marinedata/pool-c/pool.parquet", columns=cols)
    reason = [None if r in CAP_REASONS else r for r in c.column("excluded_reason").to_pylist()]
    c = c.set_column(
        cols.index("excluded_reason"), "excluded_reason", pa.array(reason, pa.string())
    )
    pq.write_table(c, meta / "pool-c-meta.parquet", compression="zstd")
    w = pq.read_table(out / "wave/pool.parquet", columns=cols)
    pq.write_table(w, meta / "imos-meta.parquet", compression="zstd")
    return [meta / "pool-c-meta.parquet", meta / "imos-meta.parquet"]


def run_select(out: Path, repo: Path, pool_d: Path, report_dir: Path) -> dict[str, Any]:
    from .curate.audit_pool import audit_sample
    from .curate.config import load_curation_config
    from .gates.pool_config import load_pool_config
    from .pool_imos_grids import write_grids

    metas = _meta_tables(out, pool_d)
    cmd = [str(repo / ".venv/bin/marinedata"), "curate", "select-pool", "--meta", *map(str, metas)]
    cmd += ["--out", str(pool_d), "--plan", str(repo / PLAN)]
    res = subprocess.run(cmd, cwd=repo, capture_output=True, text=True, check=False)
    (pool_d / "select-pool.log").write_text(res.stdout + res.stderr)
    if res.returncode != 0:
        raise RuntimeError(f"select-pool exit {res.returncode}: {(res.stdout + res.stderr)[-600:]}")
    summary = json.loads((pool_d / "selection-summary.json").read_text())
    sel = pq.read_table(pool_d / "selection.parquet").to_pylist()
    final = {r["item_id"]: r["excluded_reason"] for r in sel if r["source_id"] == SOURCE_ID}
    imos = pq.read_table(out / "wave/pool.parquet").to_pylist()
    rows = [{**r, "excluded_reason": final.get(r["id"], r["excluded_reason"])} for r in imos]
    audit_dir = pool_d / "imos-audit-pool"
    audit_dir.mkdir(exist_ok=True)
    link = audit_dir / "images"
    if not link.exists():
        link.symlink_to((out / "wave/images").resolve())
    pq.write_table(pa.Table.from_pylist(rows), audit_dir / "pool.parquet", compression="zstd")
    pq.write_table(pa.Table.from_pylist(rows), pool_d / "imos-final.parquet", compression="zstd")
    seed = load_curation_config(None).seed
    sample = audit_sample(audit_dir, rows, SOURCE_ID, load_pool_config(), seed)
    ids = {r["image_sha256"]: r["id"] for r in rows}
    # tile order is seeded-random, so tile numbers do not reveal kept (first) vs dropped (last)
    sample = sorted(
        sample, key=lambda r: hashlib.sha256(f"{seed}:grid:{r['item_id']}".encode()).hexdigest()
    )
    grids = write_grids(sample, audit_dir, report_dir, ids)
    imos_sel = [r for r in sel if r["source_id"] == SOURCE_ID]
    released = [r for r in imos_sel if r["selected"]]
    plan_summary = {
        "selected_by_source": summary["by_source"],
        "selected_by_region": summary["by_region"],
        "imos_rows_released": len(released),
        "imos_released_by_region": dict(sorted(Counter(r["region"] for r in released).items())),
        "imos_excluded_by_reason": dict(
            sorted(Counter(r["excluded_reason"] for r in imos_sel if r["excluded_reason"]).items())
        ),
        "excluded_all_sources": summary["excluded"],
        "cap_error": summary["cap_error"],
        "pre_cap_by_region": summary["pre_cap_by_region"],
        "audit": {
            "kept": sum(1 for s in sample if s["group"] == "kept"),
            "dropped": sum(1 for s in sample if s["group"] == "dropped"),
            "grids": [p.name for p in grids],
            "grid_dir": str(report_dir),
        },
    }
    return {"ids": len(ids), **plan_summary}


def write_summary(out: Path, stats: dict[str, Any], sel: dict[str, Any]) -> None:
    summary = {
        "wave": stats,
        "plan_d_selection": sel,
        "low_vis_outcome": LOW_VIS,
    }
    (out / "wave-summary.json").write_text(json.dumps(summary, indent=1, sort_keys=True))
