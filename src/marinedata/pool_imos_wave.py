"""IMOS first wave (r35): resumable fetch of the first N ranked frames, then the pilot's chain
(cascade, SSCD dedup within imos, dup vs pool-c, privacy, low-vis) and a pool-c-schema table.

The pilot's frames (the first 3,000 ranks) are reused: its status log is copied and its images are
hard-linked, so nothing is fetched twice."""

from __future__ import annotations

import json
import os
import shutil
from collections import Counter
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from .pool_imos_manifest import region_for_campaign
from .pool_imos_pilot import SOURCE_ID, outcome

LICENCE = "CC-BY-4.0"
LICENCE_URL = "https://creativecommons.org/licenses/by/4.0/"
HOME_URL = "https://imos.org.au/facility/autonomous-underwater-vehicles"
HOST = "imos-data.s3.ap-southeast-2.amazonaws.com"
VERIFIED_ON = "2026-11-16"
ATTRIBUTION = (
    "Data was sourced from Australia's Integrated Marine Observing System (IMOS) - "
    "IMOS is enabled by the National Collaborative Research Infrastructure Strategy (NCRIS). "
    "It is operated by a consortium of institutions as an unincorporated joint venture, "
    "with the University of Tasmania as Lead Agent."
)


def seed_from_pilot(pilot: Path, wave: Path) -> int:
    """Copy the pilot's status log and hard-link its images into ``wave`` (idempotent)."""
    wave.mkdir(parents=True, exist_ok=True)
    log, src = wave / "fetch-status.jsonl", pilot / "fetch-status.jsonl"
    if log.exists() or not src.is_file():
        return 0
    n = 0
    for f in sorted((pilot / "images").rglob("*.jpg")):
        dst = wave / f.relative_to(pilot)
        dst.parent.mkdir(parents=True, exist_ok=True)
        if not dst.exists():
            try:
                os.link(f, dst)
            except OSError:
                shutil.copy2(f, dst)
            n += 1
    shutil.copyfile(src, log)
    return n


def with_regions(rows: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    return [{**r, "region": region_for_campaign(r["campaign"])} for r in rows]


def append_timing(path: Path, entry: Mapping[str, Any]) -> list[dict[str, Any]]:
    runs = json.loads(path.read_text()) if path.is_file() else []
    runs = [*runs, dict(entry)]
    path.write_text(json.dumps(runs))
    return runs


def pool_table(rows: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Rows in pool-c's pool.parquet schema (licence/attribution from the registry source)."""
    out = []
    for r in rows:
        stamp = r.get("timestamp")
        out.append(
            {
                "image_sha256": r["image_sha256"],
                "id": r["id"],
                "source_id": SOURCE_ID,
                "region": r["region"],
                "status": r["status"],
                "excluded_reason": r["excluded_reason"],
                "selected": True,
                "image_path": r["image_path"],
                "license": LICENCE,
                "tier": "T1_PERMISSIVE",
                "license_verified_on": VERIFIED_ON,
                "attribution": f"{ATTRIBUTION} Campaign {r['campaign']}, dive {r['dive']}.",
                "creator": "IMOS AUV Facility",
                "title": "IMOS AUV Facility benthic stills",
                "doi": None,
                "year": int(str(stamp)[:4]) if stamp else None,
                "upstream_url": HOME_URL,
                "license_url": LICENCE_URL,
                "source_creator": "IMOS AUV Facility",
                "source_title": "IMOS AUV Facility - tropical benthic stills (pool view)",
                "source_url": HOME_URL,
                "download_host": HOST,
                "tdm_signal": "none",
                "privacy_flag": r.get("privacy_flag"),
                "lat": r.get("lat"),
                "lon": r.get("lon"),
                "location_sensitive": False,
                "capture_date": str(stamp) if stamp else None,
                "split_group": r["split_group"],
                "group_keys": [r["split_group"]],
                "curation_reasons": list(r.get("curation_reasons") or []),
                "dup_cluster_id": r.get("dup_cluster_id"),
                "campaign": r["campaign"],
                "dive": r["dive"],
                "depth_m": r.get("depth_m"),
                "wire_bytes": r.get("wire_bytes", 0),
                "stored_bytes": r.get("stored_bytes", 0),
            }
        )
    return out


def outcome_counts(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    return {
        "outcomes": dict(sorted(Counter(outcome(r) for r in rows).items())),
        "outcomes_detail": dict(
            sorted(
                Counter(
                    str(r["excluded_reason"] or "kept")
                    for r in rows
                    if outcome(r) in {"cascade", "dup", "fetch_failed", "decode_failed"}
                ).items()
            )
        ),
    }
