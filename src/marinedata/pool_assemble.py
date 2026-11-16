"""``marinedata pool assemble``: fetch-status + metadata tables -> the pool directory the gate and
the export read (``pool.parquet``, ``pool-context.json``, ``pool-emb.npy``, ``eval-emb.npy``).

Per fetched row: licence/tier from the registry source, per-record attribution from the metadata
table (:mod:`pool_attribution`), the host's TDM signal from ``harvest-policy.json``. Then the cheap
curation cascade (thresholds in ``registry/curation.yaml``), near-duplicate clustering and
decontamination against ``--eval-images``. The embedding is a 256-bit pHash proxy (SSCD weights are
not shipped): ``pool-context.json`` records that, so the gate can never read it as an SSCD run.
Rows are never dropped: every row stays with an ``excluded_reason``."""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

from .pool_attribution import record_attribution, source_creator

PROXY_BITS = 256
PROXY_HAMMING = 10  # of 256 bits


class AssembleError(RuntimeError):
    pass


def find_table(source_id: str, dirs: Sequence[Path]) -> Path:
    """First ``metadata-<source>.parquet`` in ``dirs`` (listed order wins); raises when absent."""
    for d in dirs:
        path = Path(d) / f"metadata-{source_id}.parquet"
        if path.is_file():
            return path
    raise AssembleError(f"no metadata-{source_id}.parquet in {[str(d) for d in dirs]}")


def read_table_rows(path: Path, ids: Sequence[str]) -> dict[str, dict[str, Any]]:
    """Rows for ``ids`` only, keyed by id (a 2M-row table is never turned into dicts)."""
    import pyarrow as pa
    import pyarrow.compute as pc
    import pyarrow.parquet as pq

    table = pq.read_table(path)
    hit = table.filter(pc.is_in(table["id"], value_set=pa.array(sorted(set(ids)), pa.string())))
    return {m["id"]: m for m in hit.to_pylist()}


def tdm_signal(policy: Mapping[str, Mapping[str, Any]], host: str | None) -> str:
    row = policy.get(host or "")
    if not row:
        return "unknown"
    reserved = (
        row.get("tdmrep_reserved") or row.get("tdm_reservation_header") or row.get("tdmrep_policy")
    )
    return "reserved" if reserved else "none"


def spec_host(source_id: str, specs_dir: Path | None = None) -> str | None:
    """Host a source's tar-shard rows are downloaded from: the first ``harvest.policy_hosts`` (else
    ``api_hosts``) entry of its ingest spec. Shard rows carry an empty ``url``, so the host cannot
    come from the row; without this their ``tdm_signal`` would be ``unknown`` (r23)."""
    import yaml

    root = specs_dir or Path(__file__).resolve().parents[2] / "registry" / "ingest-specs"
    path = root / f"{source_id}.yaml"
    if not path.is_file():
        return None
    harvest = (yaml.safe_load(path.read_text()) or {}).get("harvest") or {}
    hosts = harvest.get("policy_hosts") or harvest.get("api_hosts") or []
    return str(hosts[0]) if hosts else None


def row_host(url: str | None, source_id: str) -> str | None:
    return urlparse(url or "").hostname or spec_host(source_id)


def restamp_hosts(
    rows: Sequence[Mapping[str, Any]], policy: Mapping[str, Any]
) -> list[dict[str, Any]]:
    """New rows: a missing ``download_host`` is filled from the spec, ``tdm_signal`` recomputed.
    Rows that already have a host are returned unchanged (immutable update)."""
    out: list[dict[str, Any]] = []
    for r in rows:
        if r.get("download_host"):
            out.append(dict(r))
            continue
        host = spec_host(r["source_id"])
        out.append({**r, "download_host": host, "tdm_signal": tdm_signal(policy, host)})
    return out


def _num(v: object) -> float | None:
    return None if v in (None, "") else float(v)  # type: ignore[arg-type]


def build_rows(
    status: Sequence[Mapping[str, Any]],
    tables: Mapping[str, Mapping[str, Mapping[str, Any]]],
    registry: Any,
    policy: Mapping[str, Mapping[str, Any]],
) -> list[dict[str, Any]]:
    """One pool row per fetch-status row (``not_in_shard`` rows are not part of the sample)."""
    rows: list[dict[str, Any]] = []
    for r in status:
        if r["status"] == "not_in_shard":
            continue
        sid, iid = r["source_id"], r["item_id"]
        try:
            m = tables[sid][iid]
        except KeyError as exc:
            raise AssembleError(f"{sid}/{iid}: not in the metadata table") from exc
        src = registry.source(sid)
        host = row_host(r["url"], sid)
        reason = r["excluded_reason"] or None
        if r["status"] != "fetched" and not reason:
            reason = "fetch_failed"
        base = {"id": iid, "source_id": sid}
        rows.append(
            {
                "image_sha256": r["image_sha256"]
                or hashlib.sha256(f"{sid}:{iid}".encode()).hexdigest(),
                "id": iid,
                "source_id": sid,
                "region": m["region"],
                "status": r["status"],
                "excluded_reason": reason,
                "selected": True,
                "image_path": r["path"] or None,
                "license": src.licence.id,
                "tier": src.licence.tier.value,
                "license_verified_on": str(src.verification.verified_on),
                "attribution": m["attribution"],
                **record_attribution(base, src, m),
                "source_creator": source_creator(src),
                "source_title": src.name,
                "source_url": src.homepage,
                "download_host": host,
                "tdm_signal": tdm_signal(policy, host),
                "privacy_flag": None,
                "lat": _num(m.get("lat")),
                "lon": _num(m.get("lon")),
                "location_sensitive": True
                if src.location_sensitive is None
                else bool(src.location_sensitive),
                "capture_date": str(m["datetime"]) if m.get("datetime") else None,
                "split_group": m["split_group"],
                "group_keys": [m["split_group"]],
                "curation_reasons": [],
                "dup_cluster_id": None,
            }
        )
    return rows


def apply_post_fetch_caps(rows: Sequence[Mapping[str, Any]], cfg: Any) -> list[dict[str, Any]]:
    """Re-apply the per-source / per-region caps on the rows retained after SSCD dedup + privacy.

    Reuses ``gates.pool_caps.apply_caps`` (seeded hash ranking of ``image_sha256``, so the trim
    is spread across split_group like the selection step and iterates to a fixed point); trimmed
    rows get ``cap_source`` / ``cap_region``. Raises ``PoolCapError`` when the caps cannot hold."""
    from .gates.pool_caps import apply_caps

    return apply_caps(rows, cfg)


def _reason_class(reason: str) -> str:
    """``dup:<cluster>`` / ``decon:<id>`` count as one reason each, others keep 40 characters."""
    head = reason.split(":")[0]
    return head if head in ("dup", "decon") else reason[:40]


def per_source_table(rows: Sequence[Mapping[str, Any]]) -> dict[str, dict[str, Any]]:
    """Counts after each stage (rows -> fetched -> cascade -> dedup -> decon) per source."""
    tab: dict[str, dict[str, Any]] = {}
    starts = lambda r, p: (r["excluded_reason"] or "").startswith(p)  # noqa: E731
    for sid in sorted({r["source_id"] for r in rows}):
        rs = [r for r in rows if r["source_id"] == sid]
        f = [r for r in rs if r["status"] == "fetched"]
        cas = [r for r in f if not starts(r, "cascade:")]
        ded = [r for r in cas if not starts(r, "dup:")]
        tab[sid] = {
            "rows": len(rs),
            "fetched": len(f),
            "after_cascade": len(cas),
            "after_dedup": len(ded),
            "after_decon": len([r for r in ded if not r["excluded_reason"]]),
            "dropped": dict(
                sorted(
                    Counter(
                        _reason_class(r["excluded_reason"]) for r in rs if r["excluded_reason"]
                    ).items()
                )
            ),
        }
    return tab


def inputs_digest(rows: Sequence[Mapping[str, Any]]) -> str:
    return hashlib.sha256("\n".join(r["image_sha256"] for r in rows).encode()).hexdigest()


def write_pool_dir(pool_dir: Path, rows: list[dict[str, Any]], context: Mapping[str, Any]) -> None:
    import pyarrow as pa
    import pyarrow.parquet as pq

    (pool_dir / "pool-context.json").write_text(json.dumps(context, indent=1, sort_keys=True))
    pq.write_table(pa.Table.from_pylist(rows), pool_dir / "pool.parquet")
