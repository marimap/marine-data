"""Restore cascade-dropped rows of the sources a plan turns the cascade off for (r25).

``cascade_off_sources`` in the plan -> rows with ``excluded_reason`` ``cascade:*`` of those sources
lose the mark and go back through the normal path: SSCD embed (restored rows only; the cached
``pool-emb.npy`` rows are reused) -> near-duplicate check against the pool's live rows (cosine >=
the dedup run's ``min_cos``; the first restored row in sha order stays) -> decon against the cached
eval embeddings -> privacy scan of the survivors only -> post-fetch caps re-applied from scratch.
Writes ``pool.parquet`` and ``pool-emb.npy`` (backups ``*.pre-r25``) and ``pool-context.json``
(``privacy_scanned``). Usage: pool_restore_cascade.py POOL_DIR PLAN_YAML WEIGHTS_DIR
"""

from __future__ import annotations

import hashlib
import json
import shutil
import sys
from collections import Counter
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from marinedata.gates.pool_caps import CAP_REGION, CAP_SOURCE, retained

CASCADE = "cascade:"
Embed = Callable[[Sequence[Path]], np.ndarray]


def _cluster(sha: str) -> str:
    return "dc-" + hashlib.sha256(sha.encode()).hexdigest()[:16]


def restore(
    rows: Sequence[dict[str, Any]],
    emb: np.ndarray,
    sources: Sequence[str],
    pool_dir: Path,
    embed_fn: Embed,
    min_cos: float,
    eval_emb: np.ndarray,
    eval_ids: Sequence[str],
    decon_cos: float,
) -> tuple[list[dict[str, Any]], np.ndarray, dict[str, Counter]]:
    """New rows, new embeddings, per-source counters (restored/dup/decon). Privacy runs after."""
    out = [dict(r) for r in rows]
    emb = emb.copy()
    stats: dict[str, Counter] = {s: Counter() for s in sources}
    for r in out:  # caps are re-applied from scratch by the caller; clear the old marks first
        if r["excluded_reason"] in (CAP_SOURCE, CAP_REGION):
            r["excluded_reason"] = None
    todo = sorted(
        (
            i
            for i, r in enumerate(out)
            if r["source_id"] in stats
            and str(r["excluded_reason"] or "").startswith(CASCADE)
            and r["status"] == "fetched"
        ),
        key=lambda i: out[i]["image_sha256"],
    )
    if not todo:
        return out, emb, stats
    emb[todo] = embed_fn([pool_dir / out[i]["image_path"] for i in todo])
    done = set(todo)
    live = np.array(
        [i for i, r in enumerate(out) if i not in done and retained(r) and emb[i].any()], dtype=int
    )
    kept_new: list[int] = []
    for i in todo:
        r, s = out[i], out[i]["source_id"]
        stats[s]["restored"] += 1
        r["excluded_reason"], r["curation_reasons"] = None, ["cascade_off"]
        pool_idx = np.concatenate([live, np.array(kept_new, dtype=int)])
        sims = emb[pool_idx] @ emb[i] if len(pool_idx) else np.zeros(0, np.float32)
        j = int(np.argmax(sims)) if len(sims) else -1
        if j >= 0 and sims[j] >= min_cos:
            near = out[int(pool_idx[j])]
            cid = near.get("dup_cluster_id") or _cluster(near["image_sha256"])
            r["dup_cluster_id"], r["excluded_reason"] = cid, f"dup:{cid}"
            stats[s]["dup"] += 1
            continue
        r["dup_cluster_id"] = _cluster(r["image_sha256"])
        if len(eval_emb):
            ev = eval_emb @ emb[i]
            e = int(np.argmax(ev))
            if ev[e] >= decon_cos:
                r["excluded_reason"] = (
                    f"decon: near-duplicate of eval/test {eval_ids[e]} (cos={ev[e]:.3f})"
                )
                r["curation_reasons"] = ["cascade_off", "decon"]
                stats[s]["decon"] += 1
                continue
        kept_new.append(i)
    return out, emb, stats


def _privacy(rows, pool_dir, face_w, person_w, scan_fn=None):  # type: ignore[no-untyped-def]
    from marinedata.pool_privacy import run_privacy_stage

    idx = [i for i, r in enumerate(rows) if "cascade_off" in (r.get("curation_reasons") or [])]
    sub = [rows[i] for i in idx]
    new_sub, scanned, summary = run_privacy_stage(sub, pool_dir, face_w, person_w, False, scan_fn)
    out = list(rows)
    for i, r in zip(idx, new_sub, strict=True):
        out[i] = r
    return out, scanned, summary


def main(pool: Path, plan_path: Path, weights: Path) -> int:
    import pyarrow as pa
    import pyarrow.parquet as pq

    from marinedata.curate.pool_plan import load_plan
    from marinedata.gates.pool_config import load_pool_config
    from marinedata.pool_assemble import apply_post_fetch_caps
    from marinedata.pool_embed import sscd_embed_fn

    plan = load_plan(plan_path)
    sources = sorted(plan["cascade_off_sources"])
    ctx_path = pool / "pool-context.json"
    ctx = json.loads(ctx_path.read_text())
    table = pq.read_table(pool / "pool.parquet")
    rows = table.to_pylist()
    emb = np.load(pool / "pool-emb.npy")
    eval_emb = np.load(pool / "eval-emb.npy")
    run = ctx["dedup_run"]
    for name in ("pool.parquet", "pool-emb.npy"):
        if not (pool / f"{name}.pre-r25").exists():
            shutil.copy2(pool / name, pool / f"{name}.pre-r25")
    if not (pool / "privacy.parquet.pre-r25").exists():
        shutil.copy2(pool / "privacy.parquet", pool / "privacy.parquet.pre-r25")
    new, emb2, stats = restore(
        rows,
        emb,
        sources,
        pool,
        sscd_embed_fn(weights / "sscd_disc_mixup.torchscript.pt"),
        run["min_cos"],
        eval_emb,
        ctx["eval_ids"],
        run["decon_min_cos"],
    )
    new, scanned, _ = _privacy(
        new, pool, weights / "face_detection_yunet_2023mar.onnx", weights, None
    )
    for s in sources:
        stats[s]["privacy_face"] = sum(
            1
            for r in new
            if r["source_id"] == s
            and "cascade_off" in (r.get("curation_reasons") or [])
            and r["excluded_reason"] == "privacy_face"
        )
    capped = apply_post_fetch_caps(new, load_pool_config())
    for s in sources:
        stats[s]["retained_after_caps"] = sum(
            1
            for r in capped
            if r["source_id"] == s
            and "cascade_off" in (r.get("curation_reasons") or [])
            and retained(r)
        )
    pq.write_table(pa.Table.from_pylist(capped, schema=table.schema), pool / "pool.parquet")
    np.save(pool / "pool-emb.npy", emb2)
    ctx_path.write_text(
        json.dumps(
            {**ctx, "privacy_scanned": int(ctx["privacy_scanned"]) + scanned},
            indent=1,
            sort_keys=True,
        )
        + "\n"
    )
    print(json.dumps({"privacy_scanned_new": scanned, "stats": stats}, indent=1, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main(Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])))
