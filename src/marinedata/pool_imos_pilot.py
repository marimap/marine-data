"""IMOS pilot pieces (r34): fetch ranked frames one at a time (resize, drop the original),
duplicate check against an existing pool, low-visibility rule. The stages that already exist
(cascade, SSCD dedup, privacy) are reused from ``pool_stages`` / ``pool_privacy`` by the driver."""

from __future__ import annotations

import hashlib
import json
import threading
import time
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np

from .pool_fetch_resize import DecodeFailed, ResizeSpec, check_free, resize_image
from .pool_imos_manifest import Frame, object_url, region_for_campaign
from .pool_imos_s3 import S3Client

SOURCE_ID = "imos-auv-pool"
DUP_POOL = "dup_pool"
LOW_VIS = "low_visibility"


def image_rel(sha: str) -> str:
    return f"images/{SOURCE_ID}/{sha[:2]}/{sha}.jpg"


def fetch_frame(client: S3Client, f: Frame, out: Path, spec: ResizeSpec) -> dict[str, Any]:
    """One frame: GET, resize, store the JPEG only. Never raises on a bad image (a row says why)."""
    t0 = time.monotonic()
    row: dict[str, Any] = {
        "source_id": SOURCE_ID,
        "id": f.key,
        "campaign": f.campaign,
        "dive": f.dive,
        "region": region_for_campaign(f.campaign),
        "timestamp": f.timestamp,
        "lat": f.lat,
        "lon": f.lon,
        "depth_m": f.depth_m,
        "split_group": f"imos-auv/{f.campaign}/{f.dive}",
        "status": "failed",
        "excluded_reason": "fetch_failed",
        "image_path": None,
        "image_sha256": None,
        "curation_reasons": [],
        "wire_bytes": 0,
        "stored_bytes": 0,
    }
    try:
        data = client.get(object_url(f.key))
    except Exception as exc:  # recorded per row; Throttled is the caller's stop signal
        from .pool_imos_s3 import Throttled

        if isinstance(exc, Throttled):
            raise
        row["excluded_reason"] = f"fetch_failed:{type(exc).__name__}"
        return {**row, "secs": time.monotonic() - t0}
    row["wire_bytes"] = len(data)
    try:
        jpeg, meta = resize_image(data, spec)
    except DecodeFailed as exc:
        row["excluded_reason"] = f"decode_failed:{str(exc)[:80]}"
        return {**row, "secs": time.monotonic() - t0}
    sha = hashlib.sha256(jpeg).hexdigest()
    path = out / image_rel(sha)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(jpeg)
    return {
        **row,
        "status": "fetched",
        "excluded_reason": None,
        "image_path": image_rel(sha),
        "image_sha256": sha,
        "stored_bytes": len(jpeg),
        "width": meta["width"],
        "height": meta["height"],
        "secs": time.monotonic() - t0,
    }


def fetch_ranked(
    client: S3Client,
    frames: Sequence[Frame],
    out: Path,
    spec: ResizeSpec,
    min_free_bytes: int,
    log: Path,
    on_row: Callable[[int, dict[str, Any]], None] | None = None,
    workers: int = 8,
) -> list[dict[str, Any]]:
    """Resumable: ``log`` (jsonl, a row per frame) is read first; logged frames are skipped."""
    done: dict[str, dict[str, Any]] = {}
    if log.is_file():
        for line in log.read_text().splitlines():
            r = json.loads(line)
            done[r["id"]] = r
    todo = [(i, f) for i, f in enumerate(frames) if f.key not in done]
    check_free(out, min_free_bytes)

    stop = threading.Event()

    def one(item: tuple[int, Frame]) -> tuple[int, dict[str, Any]]:
        if stop.is_set():
            raise RuntimeError("stopped after an earlier error")
        try:
            check_free(out, min_free_bytes)
            return item[0], fetch_frame(client, item[1], out, spec)
        except BaseException:
            stop.set()  # the other queued frames stop at once (Throttled, DiskLow, ...)
            raise

    with log.open("a") as fh, ThreadPoolExecutor(workers) as pool:
        for i, row in pool.map(one, todo):
            done[row["id"]] = row
            fh.write(json.dumps(row, sort_keys=True) + "\n")
            fh.flush()
            if on_row:
                on_row(i, row)
    return [done[f.key] for f in frames]


def dup_vs_pool(
    rows: Sequence[Mapping[str, Any]], emb: np.ndarray, ref: np.ndarray, min_cos: float
) -> list[dict[str, Any]]:
    """Rows whose embedding has cosine >= ``min_cos`` with any ``ref`` row get ``dup_pool``.
    Only live fetched rows are compared (``emb`` is aligned with ``rows``; unit vectors)."""
    out = [dict(r) for r in rows]
    live = [i for i, r in enumerate(out) if r["status"] == "fetched" and not r["excluded_reason"]]
    if not live or not len(ref):
        return out
    for lo in range(0, len(live), 512):
        idx = live[lo : lo + 512]
        best = (emb[idx] @ ref.T).max(axis=1)
        for i, b in zip(idx, best, strict=True):
            if b >= min_cos:
                out[i]["excluded_reason"] = DUP_POOL
                out[i]["dup_pool_cos"] = float(b)
    return out


def apply_low_vis(
    rows: Sequence[Mapping[str, Any]],
    rule: Mapping[str, float],
    feats: Mapping[str, Mapping[str, float]],
) -> list[dict[str, Any]]:
    """Plan-rule semantics (pool_apply_plan.py): excluded unless EVERY feature >= its minimum."""
    out = [dict(r) for r in rows]
    for r in out:
        if r["status"] != "fetched" or r["excluded_reason"]:
            continue
        f = feats.get(r["image_sha256"])
        if f is not None and any(f[k] < t for k, t in rule.items()):
            r["excluded_reason"] = LOW_VIS
    return out


def outcome(row: Mapping[str, Any]) -> str:
    """Counting bucket of a row: kept, or the reason up to its first ``:``."""
    return str(row.get("excluded_reason") or "kept").split(":")[0]
