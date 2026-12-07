"""Rewrite the reviewer field of every stored P5 sheet and audit record to `maintainer` (r27).

Usage: pool_scrub_reviewer.py <pool dir>. Every sheet's original sha256 goes to
<pool dir>/audit/original-sheet-sha256.json (written once, never overwritten), then the
sheets are rewritten and the `sheet_sha256` / `full_sheet_sha256` in pool-context.json follow.
"""

from __future__ import annotations

import csv
import hashlib
import json
import sys
from pathlib import Path

REVIEWER = "maintainer"


def _sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _rewrite(p: Path) -> None:
    with p.open(newline="") as fh:
        rd = csv.DictReader(fh, delimiter="\t")
        names = list(rd.fieldnames or [])
        rows = [{**r, "reviewer": REVIEWER} for r in rd]
    with p.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=names, delimiter="\t", lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def main(pool: Path) -> int:
    sheets = sorted(
        [*pool.glob("audits/*.tsv"), *pool.glob("audit/sheets/**/*.tsv")],
        key=lambda p: str(p),
    )
    evidence = pool / "audit" / "original-sheet-sha256.json"
    if not evidence.exists():
        evidence.write_text(
            json.dumps(
                {str(p.relative_to(pool)): _sha(p) for p in sheets}, indent=1, sort_keys=True
            )
            + "\n"
        )
    for p in sheets:
        _rewrite(p)
    ctx_path = pool / "pool-context.json"
    ctx = json.loads(ctx_path.read_text())
    orig = json.loads(evidence.read_text())
    audits = {}
    for source, rec in ctx["audits"].items():
        new = {**rec, "reviewer": REVIEWER}
        main_sheet = pool / "audits" / f"{source}.tsv"
        new["sheet_sha256"] = _sha(main_sheet)
        new["original_sheet_sha256"] = {
            k: v for k, v in sorted(orig.items()) if k.startswith(f"audits/{source}.")
        }
        for cand in (f"{source}.full.tsv", f"{source}.r24.tsv"):
            if (pool / "audits" / cand).is_file() and "full_sheet_sha256" in rec:
                new["full_sheet_sha256"] = _sha(pool / "audits" / cand)
                break
        audits[source] = new
    ctx_path.write_text(json.dumps({**ctx, "audits": audits}, indent=1, sort_keys=True) + "\n")
    bak = pool / "pool-context.json.pre-r26"
    if bak.is_file():
        bak.write_text(
            json.dumps(
                {
                    **json.loads(bak.read_text()),
                    "audits": {
                        s: {**r, "reviewer": REVIEWER}
                        for s, r in json.loads(bak.read_text()).get("audits", {}).items()
                    },
                },
                indent=1,
                sort_keys=True,
            )
            + "\n"
        )
    print(json.dumps({"sheets": len(sheets), "sources": sorted(audits)}))
    return 0


if __name__ == "__main__":
    sys.exit(main(Path(sys.argv[1])))
