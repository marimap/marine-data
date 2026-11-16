"""Pretrain-pool release gate (ROADMAP C.7-C.8). Each assertion RAISES (a failure line) on its
fixture; a check that could not run is a failure, never a pass.

Assertions (retained rows only; a row with ``excluded_reason`` is out of the pool):

* P1 licence: required licence fields non-null and ``tier`` in ``allow_tiers`` (D9: T0/T1).
* P2 policy: ``tdm_signal`` in ``tdm_ok``; the row's download host has a harvest policy row whose
  verdict is allowed or allowed-api (D11; such hosts are listed as ``api_route_hosts`` in the
  summary). A host with no row fails; D8: a reserved host blocks even CC items.
* P3 no pool ``image_sha256`` / ``dup_cluster_id`` in a labelled val/test/ood/probe group.
* P4 no pool group key equals a group key of a labelled eval group.
* P5 a passing, hash-verified (``curate audit-ingest``) curation audit for every source with
  >= ``audit.min_source_rows`` rows. When no
  source reaches the threshold the check did not run: verdict ``not_applicable`` (reason and
  per-source counts in ``counts``), never PASS and not counted in ``checks_passed``.
* P6 privacy scan covered every row; no ``face_identifiable`` row.
* P7 dedup + decon ran at this build's inputs digest (``dedup_run``); the ANN backend is recorded;
  ``decon_flags`` pool vs labelled eval/test: a flagged pair needs an ``excluded_reason``.
* P8 caps (D10): no source above ``max_source_share``, no region above ``max_region_share``,
  region never null.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any
from urllib.parse import urlparse

import numpy as np

from ..dedup.groups import normalise_group_key, pool_keys
from . import GateResult, finish
from .pool_audit import audit_failure
from .pool_caps import CAP_REGION, CAP_SOURCE, apply_caps, retained
from .pool_config import PoolConfig

__all__ = ["CAP_REGION", "CAP_SOURCE", "NAME", "PoolInputs", "apply_caps", "run_pool_gate"]

NAME = "pool"
API_VERDICT = "allowed-api"  # D11: host reached through its documented API (listed in counts)


@dataclass
class PoolInputs:
    """Everything the gate checks besides the rows.

    ``labelled``: dicts with ``image_sha256``, ``split`` and optional ``dup_cluster_id``,
    ``group_keys``. ``policy``: ``host -> verdict``. ``audits``: ``source -> audit record``
    (``curate audit-ingest``), ``audit_sheets``: ``source -> sha256 of the stored sheet``.
    ``privacy_scanned``: rows the privacy scan covered. ``dedup_run``: ``{"ann_backend",
    "inputs_digest", "decon": bool}``. ``pool_emb`` is row-aligned with ``rows``; ``eval_emb`` is
    the labelled eval/test embeddings (``eval_ids`` names them)."""

    labelled: Sequence[Mapping[str, Any]] = ()
    policy: Mapping[str, str] = field(default_factory=dict)
    audits: Mapping[str, Any] = field(default_factory=dict)
    audit_sheets: Mapping[str, str] = field(default_factory=dict)
    privacy_scanned: int | None = None
    dedup_run: Mapping[str, Any] | None = None
    inputs_digest: str | None = None
    pool_emb: np.ndarray | None = None
    eval_emb: np.ndarray | None = None
    eval_ids: list[str] | None = None
    ann: Any = None  # dedup.ann.AnnConfig


def _blank(v: object) -> bool:
    return v is None or (isinstance(v, str) and not v.strip())


def row_host(row: Mapping[str, Any]) -> str | None:
    host = row.get("download_host") or urlparse(str(row.get("upstream_url") or "")).hostname
    return str(host).lower() if host else None


def row_keys(row: Mapping[str, Any]) -> list[str]:
    keys = row.get("group_keys")
    if keys is not None:
        return sorted({normalise_group_key(k) for k in keys})
    return sorted(
        {
            normalise_group_key(k)
            for k in pool_keys(
                row.get("source_id"),
                site_id=row.get("site_id"),
                survey_id=row.get("survey_id"),
                doi=row.get("doi"),
                sequence_id=row.get("sequence_id"),
            )
        }
    )


class _Out:
    def __init__(self) -> None:
        self.lines: list[str] = []
        self.by: Counter[str] = Counter()

    def fail(self, code: str, text: str) -> None:
        self.by[code] += 1
        self.lines.append(f"{code}: {text}")


def _p1_p2(rows: Sequence[Mapping[str, Any]], inp: PoolInputs, cfg: PoolConfig, out: _Out) -> None:
    for r in rows:
        sha = r.get("image_sha256")
        for col in cfg.required_licence_fields:
            if _blank(r.get(col)):
                out.fail("P1", f"{sha}: {col} is null")
        if not _blank(r.get("tier")) and r["tier"] not in cfg.allow_tiers:
            out.fail("P1", f"{sha}: tier {r['tier']} not in {list(cfg.allow_tiers)} (D9)")
        if r.get("tdm_signal") not in cfg.tdm_ok:
            out.fail("P2", f"{sha}: tdm_signal {r.get('tdm_signal')!r} not in {list(cfg.tdm_ok)}")
        host = row_host(r)
        verdict = inp.policy.get(host) if host else None
        if host is None:
            out.fail("P2", f"{sha}: no download host")
        elif verdict is None:
            out.fail("P2", f"{sha}: host {host} has no harvest policy row")
        elif verdict not in cfg.policy_ok_verdicts:
            out.fail("P2", f"{sha}: host {host} policy verdict {verdict} (D8)")


def _eval_index(inp: PoolInputs, cfg: PoolConfig) -> tuple[set[str], set[str], set[str]]:
    shas, clusters, keys = set(), set(), set()
    for lab in inp.labelled:
        if cfg.is_eval_split(lab.get("split")):
            shas.add(lab["image_sha256"])
            if lab.get("dup_cluster_id"):
                clusters.add(lab["dup_cluster_id"])
            keys.update(normalise_group_key(k) for k in lab.get("group_keys") or ())
    return shas, clusters, keys


def _p3_p4(rows: Sequence[Mapping[str, Any]], inp: PoolInputs, cfg: PoolConfig, out: _Out) -> None:
    if not inp.labelled:
        out.fail("P3", "no labelled split map supplied: pool/eval disjointness was not checked")
        return
    shas, clusters, keys = _eval_index(inp, cfg)
    for r in rows:
        sha = r.get("image_sha256")
        if sha in shas:
            out.fail("P3", f"{sha}: pool image is in a labelled eval group")
        if r.get("dup_cluster_id") in clusters:
            out.fail(
                "P3", f"{sha}: dup_cluster_id {r['dup_cluster_id']} is in a labelled eval group"
            )
        for key in row_keys(r):
            if key in keys:
                out.fail("P4", f"{sha}: group key {key} equals a labelled eval group key")


def _p5_p6(
    rows: Sequence[Mapping[str, Any]], inp: PoolInputs, cfg: PoolConfig, out: _Out, counts: Counter
) -> None:
    sizes = Counter(r.get("source_id") for r in rows)
    if not any(n >= cfg.audit_min_source_rows for n in sizes.values()):
        # No source reaches the audit threshold: the check did not run. That is not a pass.
        counts["not_applicable:P5"] = (
            f"no source has >= {cfg.audit_min_source_rows} retained rows; "
            f"per-source rows: {dict(sorted((str(k), v) for k, v in sizes.items()))}"
        )
    for source, n in sorted(sizes.items(), key=lambda kv: str(kv[0])):
        if n < cfg.audit_min_source_rows:
            continue
        why = (
            audit_failure(inp.audits[source], inp.audit_sheets.get(str(source)))
            if source in inp.audits
            else "missing"
        )
        rec = inp.audits.get(source)
        if isinstance(rec, Mapping):
            counts[f"p5:{source}"] = {
                "n_kept": rec.get("n_kept", rec.get("n_kept_decided")),
                "n_content_dropped": rec.get("n_content_dropped", rec.get("n_dropped_decided")),
                "kept_precision": rec.get("precision"),
                "unsure": rec.get("unsure"),
                "dropped_reef": rec.get("dropped_reef"),
                "dropped_reef_mode": rec.get("dropped_reef_mode", "gating"),
                "verdict": rec.get("verdict"),
            }
        if why:
            out.fail("P5", f"source {source} ({n} rows): curation audit {why}")
    if inp.privacy_scanned is None or inp.privacy_scanned < len(rows):
        out.fail("P6", f"privacy scan covered {inp.privacy_scanned} of {len(rows)} rows")
    for r in rows:
        if r.get("privacy_flag") in cfg.privacy_fail_flags:
            out.fail("P6", f"{r.get('image_sha256')}: privacy_flag {r['privacy_flag']}")


def _decon(
    all_rows: Sequence[Mapping[str, Any]], inp: PoolInputs, out: _Out, counts: Counter
) -> None:
    if inp.pool_emb is None or inp.eval_emb is None:
        out.fail("P7", "decon not run: pool/eval embeddings missing")
        return
    if len(inp.pool_emb) != len(all_rows):
        out.fail("P7", f"decon: {len(inp.pool_emb)} embeddings for {len(all_rows)} rows")
        return
    from ..dedup.ann import AnnConfig, decon_flags

    flags = decon_flags(inp.pool_emb, inp.eval_emb, inp.ann or AnnConfig(), inp.eval_ids)
    counts["decon_flagged_pairs"] = len(flags)
    for f in flags:
        row = all_rows[f.pool_idx]
        if retained(row):
            out.fail("P7", f"{row.get('image_sha256')}: {f.reason}; no excluded_reason")


def _p7(
    all_rows: Sequence[Mapping[str, Any]],
    inp: PoolInputs,
    cfg: PoolConfig,
    out: _Out,
    counts: Counter,
) -> None:
    run = inp.dedup_run
    if not run:
        out.fail("P7", "no dedup run recorded")
    else:
        backend = run.get("ann_backend")
        counts[f"ann_backend:{backend}"] = 1
        if backend not in cfg.ann_backends:
            out.fail("P7", f"ann backend {backend!r} not in {list(cfg.ann_backends)}")
        if _blank(inp.inputs_digest) or run.get("inputs_digest") != inp.inputs_digest:
            out.fail("P7", "dedup ran at a different inputs digest than this build")
        if run.get("decon") is not True:
            out.fail("P7", "dedup run did not include decon")
    _decon(all_rows, inp, out, counts)


def _p8(rows: Sequence[Mapping[str, Any]], cfg: PoolConfig, out: _Out, counts: Counter) -> None:
    total = len(rows)
    if total == 0:
        out.fail("P8", "the pool is empty")
        return
    for r in rows:
        if _blank(r.get("region")):
            out.fail("P8", f"{r.get('image_sha256')}: region is null")
        if _blank(r.get("source_id")):
            out.fail("P8", f"{r.get('image_sha256')}: source_id is null")
    for column, share, label in (
        ("source_id", cfg.max_source_share, "source"),
        ("region", cfg.max_region_share, "region"),
    ):
        by = Counter(r.get(column) for r in rows if not _blank(r.get(column)))
        for value, n in sorted(by.items(), key=lambda kv: str(kv[0])):
            if n / total > share + 1e-12:
                out.fail("P8", f"{label} {value} holds {n / total:.1%} > {share:.0%} of the pool")
        counts[f"max_{label}_share"] = round(max(by.values(), default=0) / total, 4)


def run_pool_gate(
    rows: Sequence[Mapping[str, Any]], inp: PoolInputs, cfg: PoolConfig | None = None
) -> GateResult:
    cfg = cfg or PoolConfig()
    kept = [r for r in rows if retained(r)]
    out, counts = _Out(), Counter()
    counts["rows"], counts["retained"] = len(rows), len(kept)
    counts["excluded"] = len(rows) - len(kept)
    _p1_p2(kept, inp, cfg, out)
    _p3_p4(kept, inp, cfg, out)
    _p5_p6(kept, inp, cfg, out, counts)
    _p7(rows, inp, cfg, out, counts)
    _p8(kept, cfg, out, counts)
    by_reason: dict[str, int] = defaultdict(int)
    for r in rows:
        if not retained(r):
            by_reason[str(r["excluded_reason"]).split(":")[0]] += 1
    counts.update({f"excluded:{k}": v for k, v in by_reason.items()})
    for code in ("P1", "P2", "P3", "P4", "P5", "P6", "P7", "P8"):
        counts[f"failed:{code}"] = out.by[code]
    na = sorted(k.split(":")[1] for k in counts if str(k).startswith("not_applicable:"))
    for code in ("P1", "P2", "P3", "P4", "P5", "P6", "P7", "P8"):
        counts[f"verdict:{code}"] = (
            "not_applicable" if code in na else "FAIL" if out.by[code] else "PASS"
        )
    counts["checks_passed"] = sum(counts[f"verdict:P{i}"] == "PASS" for i in range(1, 9))
    counts["checks_not_applicable"] = len(na)
    hosts = {row_host(r) for r in kept}
    api_hosts = sorted(h for h in hosts if h and inp.policy.get(h) == API_VERDICT)
    return finish(NAME, {**counts, "api_route_hosts": api_hosts}, out.lines)
