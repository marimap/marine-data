"""``curate audit-ingest``: filled review sheet(s) -> pool-context ``audits`` (ROADMAP C.5 / P5)."""

from __future__ import annotations

import csv
import json
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from ..gates.pool_audit import sha256_file, sheet_path
from ..gates.pool_config import PoolConfig
from .audit_pool import (
    KEPT,
    REVIEW_COLUMNS,
    SHEET_COLUMNS,
    VERDICTS,
    is_content_drop,
    is_privacy_drop,
    load_pool_sample,
)
from .audit_topup import TopupSpec

REVIEWER_RECORDED = "maintainer"  # audit records never hold a personal name or e-mail
DROPPED_REEF_GATING = "gating"
DROPPED_REEF_INFORMATIONAL = "informational"
DROPPED_REEF_MODES = (DROPPED_REEF_GATING, DROPPED_REEF_INFORMATIONAL)


@dataclass(frozen=True)
class TopupInput:
    """A P5 top-up: the sheet = ``base_sheet`` rows + the regenerated top-up sample (own seed)."""

    base_sheet: Path
    seed: int
    spec: TopupSpec
    sample: list[dict[str, Any]]
    candidates: Path | None = None  # recorded dropped-candidate list the sample was drawn from


class AuditSheetError(ValueError):
    """The sheet cannot be ingested (partial, wrong ids, wrong source, ...). Nothing is written."""


def read_sheets(tsvs: Sequence[Path]) -> list[dict[str, str]]:
    rows: list[dict[str, str]] = []
    for tsv in tsvs:
        with tsv.open(newline="") as fh:
            reader = csv.DictReader(fh, delimiter="\t")
            missing = [c for c in REVIEW_COLUMNS if c not in (reader.fieldnames or [])]
            if missing:
                raise AuditSheetError(f"{tsv}: missing columns {missing}")
            rows += [{c: (r.get(c) or "").strip() for c in SHEET_COLUMNS} for r in reader]
    return rows


def _validate(rows: list[dict[str, str]], sample: list[dict[str, Any]], source: str) -> None:
    other = sorted({r["source_id"] for r in rows if r["source_id"] != source})
    if other:
        raise AuditSheetError(f"sheet rows belong to other sources: {other}")
    ids = [r["item_id"] for r in rows]
    dup = sorted({i for i in ids if ids.count(i) > 1})
    if dup:
        raise AuditSheetError(f"duplicate item ids in sheet: {dup[:5]}")
    want = {s["item_id"] for s in sample}
    got = set(ids)
    if got != want:
        raise AuditSheetError(
            f"sheet ids do not match the seeded sample for {source}: "
            f"{len(want - got)} missing, {len(got - want)} unexpected "
            "(same pool dir, --seed and pool config as the review pages?)"
        )
    blank = [r["item_id"] for r in rows if not r["verdict"]]
    if blank:
        raise AuditSheetError(f"partial sheet: {len(blank)} of {len(rows)} verdicts are blank")
    bad = sorted({r["verdict"] for r in rows} - set(VERDICTS))
    if bad:
        raise AuditSheetError(f"verdicts must be one of {list(VERDICTS)}, got {bad}")
    groups = {s["item_id"]: s["group"] for s in sample}
    clash = [r["item_id"] for r in rows if r["group"] and r["group"] != groups[r["item_id"]]]
    if clash:
        raise AuditSheetError(f"group column disagrees with the sample for {len(clash)} rows")
    if any(not r["reviewer"] for r in rows):
        raise AuditSheetError("reviewer is blank on some rows")


def _topup_sample(topup: TopupInput, source: str) -> list[dict[str, Any]]:
    """Base sheet rows (their stored group/reason) followed by the regenerated top-up sample."""
    base = read_sheets([topup.base_sheet])
    foreign = sorted({r["source_id"] for r in base if r["source_id"] != source})
    if foreign or topup.spec.source != source:
        raise AuditSheetError(f"top-up base sheet / spec are not for {source}: {foreign}")
    ids = {r["item_id"] for r in base}
    clash = ids & {s["item_id"] for s in topup.sample}
    if clash or len(ids) != len(base):
        raise AuditSheetError(
            f"top-up overlaps the base sheet or the base has duplicates: {len(clash)}"
        )
    kept = [
        {"group": r["group"], "item_id": r["item_id"], "excluded_reason": r["excluded_reason"]}
        for r in base
    ]
    return kept + list(topup.sample)


def _topup_record(topup: TopupInput, sample: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "seed": topup.seed,
        "spec": topup.spec.as_dict(),
        "base_sheet_sha256": sha256_file(topup.base_sheet),
        "n_base": len(sample) - len(topup.sample),
        "n_topup": len(topup.sample),
        **(
            {"candidates_sha256": sha256_file(topup.candidates)}
            if topup.candidates is not None
            else {}
        ),
    }


def score(
    rows: list[dict[str, str]],
    groups: dict[str, str],
    cfg: PoolConfig,
    drop_reasons: dict[str, str] | None = None,
    dropped_reef_mode: str = DROPPED_REEF_GATING,
) -> dict[str, Any]:
    """C.5 rule. Unsure is excluded from both rates and reported; too many unsure = FAIL.

    ``drop_reasons`` (item id -> excluded_reason): only content-filter drops
    (cascade/low_visibility) count toward dropped-reef; privacy_* drops are intentional
    (reported separately as n_privacy_drops_not_scored); dup/cap/fetch drops are reported, not
    judged.

    ``dropped_reef_mode``: ``gating`` (default) fails on dropped-reef > the threshold;
    ``informational`` still computes and reports it but the verdict comes from kept-precision and
    the unsure share only (a wrongly dropped frame costs data, a wrongly kept one contaminates)."""
    if dropped_reef_mode not in DROPPED_REEF_MODES:
        raise ValueError(f"dropped_reef_mode must be one of {DROPPED_REEF_MODES}")
    reasons_by_id = drop_reasons or {}
    non_content = {
        r["item_id"]
        for r in rows
        if groups[r["item_id"]] != KEPT
        and drop_reasons is not None
        and not is_content_drop(reasons_by_id.get(r["item_id"], ""))
    }
    rows_scored = [r for r in rows if r["item_id"] not in non_content]

    def reef_rate(group_is_kept: bool) -> tuple[float | None, int]:
        sel = [r for r in rows_scored if (groups[r["item_id"]] == KEPT) == group_is_kept]
        decided = [r for r in sel if r["verdict"] != "unsure"]
        reef = sum(1 for r in decided if r["verdict"] == "reef")
        return (reef / len(decided) if decided else None), len(decided)

    precision, n_kept = reef_rate(True)
    dropped_reef, n_dropped = reef_rate(False)
    unsure = sum(1 for r in rows if r["verdict"] == "unsure")
    reasons = []
    if unsure > cfg.audit_max_unsure_share * len(rows):
        reasons.append(
            f"unsure {unsure}/{len(rows)} exceeds {cfg.audit_max_unsure_share:.0%} of the sample"
        )
    if precision is None:
        reasons.append("no decided kept rows")
    elif precision < cfg.audit_min_precision:
        reasons.append(f"kept-precision {precision:.3f} < {cfg.audit_min_precision}")
    if dropped_reef_mode == DROPPED_REEF_INFORMATIONAL:
        pass
    elif dropped_reef is None:
        if not any(groups[r["item_id"]] != KEPT for r in rows):
            reasons.append("no decided dropped rows")
        # else: the sample held no content-filter drop to judge (dup/cap drops are not judged)
    elif dropped_reef > cfg.audit_max_dropped_reef:
        reasons.append(f"dropped-reef {dropped_reef:.3f} > {cfg.audit_max_dropped_reef}")
    return {
        "verdict": "FAIL" if reasons else "PASS",
        "reason": "; ".join(reasons),
        "n": len(rows),
        "n_kept_decided": n_kept,
        "n_dropped_decided": n_dropped,
        "precision": precision,
        "dropped_reef": dropped_reef,
        "dropped_reef_mode": dropped_reef_mode,
        "unsure": unsure,
        "n_dropped_non_content_ignored": len(non_content),
        "n_privacy_drops_not_scored": sum(
            1 for i in non_content if is_privacy_drop(reasons_by_id.get(i, ""))
        ),
        "privacy_drops_reef": sum(
            1
            for r in rows
            if r["item_id"] in non_content
            and is_privacy_drop(reasons_by_id.get(r["item_id"], ""))
            and r["verdict"] == "reef"
        ),
    }


def ingest(
    tsvs: Sequence[Path],
    pool_dir: Path,
    cfg: PoolConfig,
    seed: int,
    now: datetime | None = None,
    dropped_reef_mode: str = DROPPED_REEF_GATING,
    topup: TopupInput | None = None,
) -> tuple[str, dict[str, Any]]:
    """Validate, score, store the canonical sheet and update ``pool-context.json``."""
    rows = read_sheets(tsvs)
    original_sha = [sha256_file(Path(t)) for t in tsvs]
    sources = sorted({r["source_id"] for r in rows})
    if len(sources) != 1:
        raise AuditSheetError(f"a sheet must cover exactly one source, got {sources}")
    source = sources[0]
    if topup is None:
        sample, _ = load_pool_sample(pool_dir, source, cfg, seed)
    else:
        sample = _topup_sample(topup, source)
    _validate(rows, sample, source)
    groups = {s["item_id"]: s["group"] for s in sample}
    by_id = {r["item_id"]: r for r in rows}
    if topup is not None:  # base rows first, then the top-up, in the submitted order
        position = {r["item_id"]: i for i, r in enumerate(rows)}
        sample = sorted(sample, key=lambda s: position[s["item_id"]])
    canonical = [
        {
            **by_id[s["item_id"]],
            "group": s["group"],
            "excluded_reason": s["excluded_reason"],
            "reviewer": REVIEWER_RECORDED,
        }
        for s in sample
    ]
    dest = sheet_path(pool_dir, source)
    dest.parent.mkdir(parents=True, exist_ok=True)
    with dest.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=SHEET_COLUMNS, delimiter="\t", lineterminator="\n")
        w.writeheader()
        w.writerows(canonical)
    result = {
        **score(
            rows,
            groups,
            cfg,
            {s["item_id"]: s["excluded_reason"] for s in sample},
            dropped_reef_mode,
        ),
        "reviewer": REVIEWER_RECORDED,
        "original_sheet_sha256": original_sha,
        "sheet_sha256": sha256_file(dest),
        "ingested_at": (now or datetime.now(UTC)).strftime("%Y-%m-%dT%H:%M:%SZ"),
        **({"topup": _topup_record(topup, sample)} if topup is not None else {}),
    }
    ctx_path = pool_dir / "pool-context.json"
    ctx = json.loads(ctx_path.read_text()) if ctx_path.is_file() else {}
    audits = {**(ctx.get("audits") or {}), source: result}
    ctx_path.write_text(json.dumps({**ctx, "audits": audits}, indent=1, sort_keys=True) + "\n")
    return source, result
