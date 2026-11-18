"""v1.5.0 projections from the allotment code (mds-pool r49); writes nothing but the JSON.

  pool_e_projection.py BASE --tranche NAME=DIR [...] [--expect SRC:CANDIDATES:RET ...] [--out F]

BASE_POOL is pinned (its kept rows); tranches are merged as ``merge_pool`` does (new sha only);
``--expect`` adds candidates still to come (pool_tranche._expected). Result: the allotment document
of :func:`marinedata.pool_allot.project_allotments` plus rows held back per source."""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import pyarrow.parquet as pq

from marinedata.gates.pool_caps import retained
from marinedata.pool_allot import project_allotments
from marinedata.pool_tranche import _expected


def project(base: Path, tranches: list[tuple[str, Path]], expect: list[tuple[str, int, float]]):
    base_rows = pq.read_table(base / "pool.parquet").to_pylist()
    pinned = [r for r in base_rows if retained(r)]
    seen, new = {r["image_sha256"] for r in base_rows}, []
    for _name, d in tranches:
        for r in pq.read_table(d / "pool.parquet").to_pylist():
            if r["image_sha256"] not in seen:
                seen.add(r["image_sha256"])
                new.append(r)
    projected = dict(_expected(base_rows, new, expect))
    for key, n in Counter((r["source_id"], r["region"]) for r in new if retained(r)).items():
        projected[key] = projected.get(key, 0) + n
    doc = project_allotments(pinned, projected)
    held = {
        s: v["candidates"] - v["projected"]
        for s, v in doc["source"].items()
        if v["candidates"] > v["projected"]
    }
    return {**doc, "held_back_by_source": held, "held_back_total": sum(held.values())}


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("base", type=Path)
    ap.add_argument("--tranche", action="append", default=[])
    ap.add_argument("--expect", action="append", default=[])
    ap.add_argument("--out", type=Path)
    a = ap.parse_args(argv)
    tr = [(n, Path(d).expanduser()) for n, d in (i.split("=", 1) for i in a.tranche)]
    ex = [(x.split(":")[0], int(x.split(":")[1]), float(x.split(":")[2])) for x in a.expect]
    doc = project(a.base, tr, ex)
    text = json.dumps(doc, indent=1, sort_keys=True)
    if a.out:
        a.out.write_text(text)
    print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
