"""Re-record the seatizen P5 audit on the EVAL-half items that pass the low-visibility filter (r24).

Reads the stored 400-item sheet (``audits/<source>.tsv``, kept as ``audits/<source>.full.tsv``),
keeps the eval-half rows (session split of ``pool_lowvis_fit.py``) whose pool row is retained,
writes them as the canonical sheet and updates ``pool-context.json`` ``audits``. Verdict follows
the C.5 kept side (precision, unsure share); dropped-reef is reported, not scored.
Usage: pool_lowvis_audit.py POOL_DIR SOURCE_ID [--seed 0]
"""

from __future__ import annotations

import csv
import json
import shutil
import sys
from datetime import UTC, datetime
from pathlib import Path

import pyarrow.parquet as pq

from marinedata.curate.audit_pool import SHEET_COLUMNS, is_content_drop
from marinedata.gates.pool_audit import sha256_file, sheet_path
from marinedata.gates.pool_caps import retained
from marinedata.gates.pool_config import load_pool_config

sys.path.insert(0, str(Path(__file__).parent))
from pool_lowvis_fit import split_half


def main(pool: Path, source: str, seed: int) -> int:
    cfg = load_pool_config()
    dest = sheet_path(pool, source)
    full = dest.with_name(dest.stem + ".full.tsv")
    if not full.exists():
        shutil.copy2(dest, full)
    pool_rows = {
        r["image_sha256"]: r
        for r in pq.read_table(pool / "pool.parquet").to_pylist()
        if r["source_id"] == source
    }
    sheet = [r for r in csv.DictReader(full.open(), delimiter="\t")]
    ev = [r for r in sheet if split_half(r["session"], seed) == "eval"]
    kept = [
        {**r, "group": "kept", "excluded_reason": ""}
        for r in ev
        if retained(pool_rows[r["item_id"]])
    ]
    dropped = [r for r in ev if is_content_drop(pool_rows[r["item_id"]]["excluded_reason"] or "")]
    n = len(kept)
    reef = sum(r["verdict"] == "reef" for r in kept)
    unsure = sum(r["verdict"] == "unsure" for r in kept)
    decided = n - unsure
    precision = reef / decided
    dd = [r for r in dropped if r["verdict"] != "unsure"]
    reasons = []
    if precision < cfg.audit_min_precision:
        reasons.append(f"kept-precision {precision:.3f} < {cfg.audit_min_precision}")
    if unsure > cfg.audit_max_unsure_share * n:
        reasons.append(f"unsure {unsure}/{n} exceeds {cfg.audit_max_unsure_share:.0%}")
    with dest.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=SHEET_COLUMNS, delimiter="\t", lineterminator="\n")
        w.writeheader()
        w.writerows(kept)
    record = {
        "basis": "eval-half items passing the low-visibility rule (retained rows only); "
        "dropped-reef not scored here",
        "dropped_reef_info": {
            "content_dropped_eval_items": len(dropped),
            "decided": len(dd),
            "reef": sum(r["verdict"] == "reef" for r in dd),
            "unsure": len(dropped) - len(dd),
        },
        "full_sheet_sha256": sha256_file(full),
        "ingested_at": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "n": n,
        "n_kept_decided": decided,
        "precision": precision,
        "reason": "; ".join(reasons),
        "reviewer": "maintainer",
        "sheet_sha256": sha256_file(dest),
        "unsure": unsure,
        "verdict": "FAIL" if reasons else "PASS",
    }
    ctx_path = pool / "pool-context.json"
    ctx = json.loads(ctx_path.read_text())
    ctx["audits"] = {**ctx["audits"], source: record}
    ctx_path.write_text(json.dumps(ctx, indent=1, sort_keys=True) + "\n")
    print(json.dumps(record, indent=1, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main(Path(sys.argv[1]), sys.argv[2], 0))
