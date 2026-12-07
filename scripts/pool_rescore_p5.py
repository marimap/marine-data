"""Re-score the stored P5 sheets against the current pool state (r25).

Sheets (``POOL/audits/<source>.tsv``) keep the verdicts; ``group`` / ``excluded_reason`` are
refreshed from the pool (kept = retained now). Dropped-reef counts content-filter drops only
(cascade / low_visibility); privacy_* drops are intentional and reported apart; dup/cap/fetch drops
are not judged. The first run keeps the previous sheet as ``<source>.r24.tsv``.

Seatizen is scored on the EVAL half of the session split (as r24) with both variants:
(a) cascade + low_visibility, (b) low_visibility alone (cascade off). Variant (a) is the applied
one; the record carries both variants' numbers.
Usage: pool_rescore_p5.py POOL_DIR PLAN_YAML
"""

from __future__ import annotations

import csv
import json
import shutil
import sys
from datetime import UTC, datetime
from pathlib import Path

import pyarrow.parquet as pq

from marinedata.curate.audit_ingest import score
from marinedata.curate.audit_pool import SHEET_COLUMNS, is_content_drop, is_privacy_drop
from marinedata.curate.pool_plan import load_plan
from marinedata.gates.pool_audit import sha256_file, sheet_path
from marinedata.gates.pool_caps import retained
from marinedata.gates.pool_config import load_pool_config

sys.path.insert(0, str(Path(__file__).parent))
from pool_lowvis_fit import split_half

SEATIZEN = "seatizen-sessions"


def _write(path: Path, rows: list[dict]) -> None:
    with path.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=SHEET_COLUMNS, delimiter="\t", lineterminator="\n")
        w.writeheader()
        w.writerows({**r, "reviewer": "maintainer"} for r in rows)


def _refresh(sheet: list[dict], pool_rows: dict) -> list[dict]:
    return [
        {
            **r,
            "group": "kept" if retained(pool_rows[r["item_id"]]) else "dropped",
            "excluded_reason": pool_rows[r["item_id"]]["excluded_reason"] or "",
        }
        for r in sheet
    ]


def _variant(kept: list[dict], dropped: list[dict], cfg, mode: str = "gating") -> dict:  # type: ignore[no-untyped-def]
    kd = [r for r in kept if r["verdict"] != "unsure"]
    dd = [r for r in dropped if r["verdict"] != "unsure"]
    unsure = sum(r["verdict"] == "unsure" for r in kept)
    precision = sum(r["verdict"] == "reef" for r in kd) / len(kd) if kd else None
    dreef = sum(r["verdict"] == "reef" for r in dd) / len(dd) if dd else None
    reasons = []
    if precision is None or precision < cfg.audit_min_precision:
        reasons.append(f"kept-precision {precision} < {cfg.audit_min_precision}")
    if kept and unsure > cfg.audit_max_unsure_share * len(kept):
        reasons.append(f"unsure {unsure}/{len(kept)} exceeds {cfg.audit_max_unsure_share:.0%}")
    if mode == "gating" and dreef is not None and dreef > cfg.audit_max_dropped_reef:
        reasons.append(f"dropped-reef {dreef:.3f} > {cfg.audit_max_dropped_reef}")
    return {
        "n_kept": len(kept),
        "kept_decided": len(kd),
        "precision": precision,
        "unsure": unsure,
        "unsure_share": unsure / len(kept) if kept else None,
        "n_content_dropped": len(dropped),
        "dropped_decided": len(dd),
        "dropped_reef_n": sum(r["verdict"] == "reef" for r in dd),
        "dropped_nonreef_n": sum(r["verdict"] == "non-reef" for r in dd),
        "dropped_unsure": len(dropped) - len(dd),
        "dropped_reef": dreef,
        "dropped_reef_mode": mode,
        "verdict": "FAIL" if reasons else "PASS",
        "reason": "; ".join(reasons),
    }


def _seatizen(pool, dest, full, sheet, pool_rows, cfg, rule, old, now, mode):  # type: ignore[no-untyped-def]
    ev = _refresh([r for r in sheet if split_half(r["session"], 0) == "eval"], pool_rows)
    why = {r["item_id"]: r["excluded_reason"] for r in ev}
    kept = [r for r in ev if r["group"] == "kept"]
    drop_a = [r for r in ev if r["group"] != "kept" and is_content_drop(why[r["item_id"]])]
    a = _variant(kept, drop_a, cfg, mode)
    feats = {
        r["image_sha256"]: r
        for r in pq.read_table(pool / f"lowvis-features-{SEATIZEN}.parquet").to_pylist()
    }

    def ok(r: dict) -> bool:
        f = feats.get(r["item_id"])
        return f is not None and all(f[k] >= t for k, t in rule.items())

    pool_ok = [r for r in ev if why[r["item_id"]] == "" or is_content_drop(why[r["item_id"]])]
    b = _variant([r for r in pool_ok if ok(r)], [r for r in pool_ok if not ok(r)], cfg, mode)
    _write(dest, kept)
    return {
        **a,
        "n": len(kept),
        "n_kept_decided": a["kept_decided"],
        "reviewer": "maintainer",
        "sheet_sha256": sha256_file(dest),
        "full_sheet_sha256": sha256_file(full),
        "ingested_at": now,
        "basis": "r25: eval half of the session split; (a) cascade + low_visibility is applied; "
        "(b) low_visibility alone (cascade off) shown for comparison",
        "variant_a": a,
        "variant_b": b,
        "n_privacy_drops_not_scored": sum(
            is_privacy_drop(why[r["item_id"]]) for r in ev if r["group"] != "kept"
        ),
    }


def main(pool: Path) -> int:
    cfg = load_pool_config()
    plan = load_plan(Path(sys.argv[2]))
    mode = plan["p5"].get("dropped_reef", "gating")
    ctx_path = pool / "pool-context.json"
    ctx = json.loads(ctx_path.read_text())
    audits = dict(ctx["audits"])
    pool_rows = {r["image_sha256"]: r for r in pq.read_table(pool / "pool.parquet").to_pylist()}
    now = datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
    for source in sorted(audits):
        dest = sheet_path(pool, source)
        if source == SEATIZEN:
            full = dest.with_name(dest.stem + ".full.tsv")
        else:
            full = dest.with_name(dest.stem + ".r24.tsv")
            if not full.exists():
                shutil.copy2(dest, full)
        sheet = list(csv.DictReader(full.open(), delimiter="\t"))
        if source == "belize-deac-pool":
            continue  # excluded source: its FAIL record stands
        if source != SEATIZEN:
            fresh = _refresh(sheet, pool_rows)
            groups = {r["item_id"]: r["group"] for r in fresh}
            res = score(
                fresh, groups, cfg, {r["item_id"]: r["excluded_reason"] for r in fresh}, mode
            )
            _write(dest, fresh)
            audits[source] = {
                **res,
                "reviewer": "maintainer",
                "sheet_sha256": sha256_file(dest),
                "full_sheet_sha256": sha256_file(full),
                "ingested_at": now,
                "basis": "r25: stored sheet re-scored against the current pool state; privacy_* "
                "drops not scored; dropped-reef over cascade/low_visibility drops",
            }
            continue
        rule = plan["low_visibility_rules"][source]
        audits[source] = _seatizen(
            pool, dest, full, sheet, pool_rows, cfg, rule, audits[source], now, mode
        )
    notes = (
        "P5 dropped-reef scores image-content filters only (cascade, low_visibility). privacy_* "
        "drops (faces) are intentional whatever the image shows and are reported separately; "
        "dup/cap/fetch drops are not content judgements."
    )
    ctx_path.write_text(
        json.dumps({**ctx, "audits": audits, "p5_scoring_notes": notes}, indent=1, sort_keys=True)
        + "\n"
    )
    for s, a in sorted(audits.items()):
        print(s, a["verdict"], a.get("reason"), a.get("dropped_reef"), a.get("precision"))
    if SEATIZEN in audits:
        print(json.dumps({k: audits[SEATIZEN][k] for k in ("variant_a", "variant_b")}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main(Path(sys.argv[1])))
