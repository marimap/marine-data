"""Apply a pool plan's source exclusions + low-visibility rules to an assembled pool.parquet (r24).

Order: clear previous ``cap_source`` / ``cap_region`` marks -> ``excluded_sources`` ->
``low_visibility_rules`` (needs ``lowvis-features-<source>.parquet``) -> re-apply the D10 caps.
No re-fetch, no re-embedding; the sha set is unchanged. Existing reasons are never overwritten.
Usage: pool_apply_plan.py POOL_DIR PLAN_YAML
"""

from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from marinedata.curate.pool_plan import load_plan
from marinedata.gates.pool_caps import CAP_REGION, CAP_SOURCE, retained
from marinedata.gates.pool_config import load_pool_config
from marinedata.pool_assemble import apply_post_fetch_caps

LOW_VIS = "low_visibility"


def apply_plan(rows: list[dict], plan: dict, feats: dict[str, dict[str, dict]]) -> list[dict]:
    out = [
        {**r, "excluded_reason": None} if r["excluded_reason"] in (CAP_SOURCE, CAP_REGION) else r
        for r in rows
    ]
    for i, r in enumerate(out):
        if not retained(r):
            continue
        reason = plan["excluded_sources"].get(r["source_id"])
        rule = plan["low_visibility_rules"].get(r["source_id"])
        if reason:
            out[i] = {**r, "excluded_reason": reason}
        elif rule:
            f = feats[r["source_id"]].get(r["image_sha256"])
            if f is not None and any(f[k] < t for k, t in rule.items()):
                out[i] = {**r, "excluded_reason": LOW_VIS}
    return apply_post_fetch_caps(out, load_pool_config())


def main(pool: Path, plan_path: Path) -> int:
    plan = load_plan(plan_path)
    table = pq.read_table(pool / "pool.parquet")
    rows = table.to_pylist()
    feats = {
        s: {
            r["image_sha256"]: r
            for r in pq.read_table(pool / f"lowvis-features-{s}.parquet").to_pylist()
        }
        for s in plan["low_visibility_rules"]
    }
    new = apply_plan(rows, plan, feats)
    pq.write_table(pa.Table.from_pylist(new, schema=table.schema), pool / "pool.parquet")
    live = Counter(r["source_id"] for r in new if retained(r))
    reg = Counter(r["region"] for r in new if retained(r))
    print(
        json.dumps(
            {"retained_by_source": live, "retained_by_region": reg}, indent=1, sort_keys=True
        )
    )
    return 0


if __name__ == "__main__":
    sys.exit(main(Path(sys.argv[1]), Path(sys.argv[2])))
