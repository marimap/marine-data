"""Cap arithmetic for the IMOS wave (r34): how many IMOS rows the D10 caps let into the pool.

  pool_imos_caps.py POOL_C_DIR IMOS_DIR PILOT_SUMMARY_JSON OUT_JSON

Closed form (a source or region at share s of the retained total T keeps k <= s * T), then checked
with the real ``apply_caps``: at the limit nothing is trimmed, one row more trims something. The
pool-c kept set is the base; scenario (b) adds the PANGAEA trickle's expected +25k rows."""

from __future__ import annotations

import json
import math
import sys
from collections import Counter
from pathlib import Path

import pyarrow.parquet as pq

from marinedata.gates.pool_caps import apply_caps, retained
from marinedata.gates.pool_config import load_pool_config

SRC = "imos-auv-pool"
WA = "Western Australia"


def rows_of(by_pair: Counter, extra: Counter) -> list[dict]:
    out, n = [], 0
    for (src, reg), k in sorted((by_pair + extra).items()):
        for _ in range(k):
            out.append(
                {
                    "source_id": src,
                    "region": reg,
                    "image_sha256": f"{n:08d}",
                    "excluded_reason": None,
                }
            )
            n += 1
    return out


def trimmed(base: Counter, imos: Counter, cfg) -> Counter:
    after = apply_caps(rows_of(base, imos), cfg)
    return Counter((r["source_id"], r["region"]) for r in after if retained(r))


def solve(base: Counter, split_wa: bool, wa_share: float, cfg) -> int:
    def ok(x: int) -> bool:
        wa = round(x * wa_share) if split_wa else 0
        imos = Counter({(SRC, "GBR/Australia"): x - wa})
        if wa:
            imos[(SRC, WA)] = wa
        return trimmed(base, imos, cfg) == base + imos

    lo, hi = 0, 120_000
    if not ok(0):
        return -1  # the base pool alone already breaks a cap
    while lo < hi:
        mid = (lo + hi + 1) // 2
        lo, hi = (mid, hi) if ok(mid) else (lo, mid - 1)
    return lo


def main(pool_c: Path, imos: Path, pilot: Path, out: Path) -> int:
    cfg = load_pool_config()
    t = pq.read_table(pool_c / "pool.parquet", columns=["source_id", "region", "excluded_reason"])
    base = Counter((r["source_id"], r["region"]) for r in t.to_pylist() if not r["excluded_reason"])
    trickle = Counter(base)
    trickle[("pangaea-roelfsema-pool", "GBR/Australia")] += 25_000
    man = pq.read_table(
        imos / "manifest.parquet", columns=["rank", "bytes", "campaign"]
    ).to_pylist()
    man.sort(key=lambda r: r["rank"])
    cum, tot = [], 0
    for r in man:
        tot += r["bytes"]
        cum.append(tot)
    wa_n = sum(r["campaign"].startswith(("Ningaloo", "ScottReef")) for r in man)
    wa_share = wa_n / len(man)
    summ = json.loads(pilot.read_text())
    keep = summ["outcomes"].get("kept", 0) / summ["frames"]
    res: dict = {"keep_rate": keep, "wa_share_of_manifest": wa_share, "scenarios": {}}
    for name, b in (("a_pool_c", base), ("b_plus_25k_pangaea", trickle)):
        for variant, split in (("one_region_GBR/Australia", False), ("WA_own_region", True)):
            x = solve(b, split, wa_share, cfg)
            need = math.ceil(x / keep) if x > 0 and keep else 0
            need_c = min(need, len(man))
            res["scenarios"][f"{name}|{variant}"] = {
                "base_total": sum(b.values()),
                "max_imos_rows": x,
                "ranked_frames_to_fetch": need,
                "fits_in_manifest": need <= len(man),
                "wire_gb": round(cum[need_c - 1] / 1e9, 1) if need_c else 0,
            }
    res["base_by_region"] = {f"{k[0]}|{k[1]}": v for k, v in sorted(base.items())}
    out.write_text(json.dumps(res, indent=1, sort_keys=True))
    print(json.dumps(res, indent=1, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main(*(Path(a) for a in sys.argv[1:5])))
