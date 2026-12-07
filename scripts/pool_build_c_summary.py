"""Write ``SUMMARY.md`` for a plan-C pool build (r14): per source selected / fetched / failed by
reason / kept after dedup + privacy / bytes, then the gate verdicts. Read-only over the pool dir.

Usage: pool_build_c_summary.py POOL_DIR [--gates GATES.json] [--exit-codes "host=rc ..."]
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import pyarrow.parquet as pq


def _read(path: Path) -> list[dict]:
    return pq.read_table(path).to_pylist() if path.is_file() else []


def _reason(text: str) -> str:
    return (text or "").split(":", 1)[0] or "unknown"


def summarise(pool: Path) -> list[dict]:
    selected = Counter(r["source_id"] for r in _read(pool / "selection" / "fetch-rows.parquet"))
    status = _read(pool / "fetch-status.parquet")
    pool_all = _read(pool / "pool.parquet")
    # kept = no excluded_reason (r23: status is never "retained")
    kept = Counter(r["source_id"] for r in pool_all if not r.get("excluded_reason"))
    pool_rows = Counter(r["source_id"] for r in pool_all)
    excl = Counter(
        (r["source_id"], _reason(r["excluded_reason"]))
        for r in pool_all
        if r.get("excluded_reason")
    )
    per: dict[str, dict] = {}
    for s in sorted(set(selected) | {r["source_id"] for r in status}):
        rows = [r for r in status if r["source_id"] == s]
        fetched = [r for r in rows if r["status"] == "fetched"]
        reasons = Counter(
            f"{r['status']}/{_reason(r['excluded_reason'])}"
            for r in rows
            if r["status"] != "fetched"
        )
        per[s] = {
            "source": s,
            "selected": selected.get(s, 0),
            "fetched": len(fetched),
            "failed_by_reason": dict(sorted(reasons.items())),
            "pool_rows": pool_rows.get(s, 0),
            "kept": kept.get(s, 0),
            "excluded": {k[1]: v for k, v in sorted(excl.items()) if k[0] == s},
            "bytes": sum(int(r["bytes"] or 0) for r in fetched),
        }
    return list(per.values())


def render(pool: Path, gates: Path | None, exit_codes: str) -> str:
    out = ["# Plan C pool build -- summary", "", f"pool dir: `{pool}`"]
    if exit_codes:
        out.append(f"fetch exit codes: {exit_codes}")
    out += ["", "| source | selected | fetched | kept after dedup+privacy | bytes (stored) |"]
    out.append("|---|---|---|---|---|")
    rows = summarise(pool)
    for r in rows:
        out.append(
            f"| {r['source']} | {r['selected']} | {r['fetched']} | {r['kept']} | {r['bytes']} |"
        )
    total = sum(r["kept"] for r in rows) or 1
    out += ["", "## Retained share and exclusions per source"]
    out.append(
        "| source | retained | share | dup | cascade | privacy_face | low_vis | out_of_scope | "
        "cap_source | cap_region |"
    )
    out.append("|---|---|---|---|---|---|---|---|---|---|")
    for r in rows:
        e = r["excluded"]
        out.append(
            f"| {r['source']} | {r['kept']} | {r['kept'] / total:.3f} | {e.get('dup', 0)} | "
            f"{e.get('cascade', 0)} | {e.get('privacy_face', 0)} | {e.get('low_visibility', 0)} | "
            f"{e.get('out_of_scope_open_water_camera', 0)} | {e.get('cap_source', 0)} | "
            f"{e.get('cap_region', 0)} |"
        )
    regions = Counter(
        r["region"] for r in _read(pool / "pool.parquet") if not r.get("excluded_reason")
    )
    out += ["", "## Retained per region", "| region | retained | share |", "|---|---|---|"]
    out += [f"| {k} | {v} | {v / total:.3f} |" for k, v in sorted(regions.items())]
    empty = sorted({"Caribbean"} - set(regions)) if regions else []
    if empty or any(r["excluded"].get("out_of_scope_open_water_camera") for r in rows):
        out += [
            "",
            "## Notes (r24, r25)",
            "- belize-deac-pool is out of scope (`out_of_scope_open_water_camera`: Cuddeback "
            "open-water trail camera, burned-in overlay bar; P5 sheet 400/400 unsure). "
            + ("The Caribbean region is empty in this pool." if empty else ""),
            "- seatizen-sessions: `low_visibility` rule (pool-plans/plan-c.yaml); its P5 is "
            "scored on the eval half (cascade + low_visibility vs low_visibility alone, see the "
            "audit record in pool-context.json).",
            "- ncrmp-pacific-pool and pangaea-roelfsema-pool: cascade off "
            "(`cascade_off_sources`, evidence in the plan); their cascade drops were restored "
            "through dedup, privacy and caps.",
            "- P5 dropped-reef counts image-content filters only (cascade, low_visibility). "
            "`privacy_*` drops are intentional whatever the image shows and are not scored.",
        ]
    out += ["", "## Not fetched, by reason"]
    for r in rows:
        why = ", ".join(f"{k}: {v}" for k, v in r["failed_by_reason"].items()) or "none"
        out.append(f"- {r['source']}: {why}")
    out += ["", "## Gate"]
    if gates and gates.is_file():
        pool_gate = json.loads(gates.read_text()).get("pool", {})
        out.append("```json")
        out.append(
            json.dumps(pool_gate.get("verdicts", pool_gate.get("summary", pool_gate)))[:3000]
        )
        out.append("```")
    else:
        out.append("GATES.json not found (gate did not run).")
    return "\n".join(out) + "\n"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("pool_dir")
    ap.add_argument("--gates", default=None)
    ap.add_argument("--exit-codes", default="")
    a = ap.parse_args()
    pool = Path(a.pool_dir)
    (pool / "SUMMARY.md").write_text(render(pool, Path(a.gates) if a.gates else None, a.exit_codes))
    print(f"wrote {pool / 'SUMMARY.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
