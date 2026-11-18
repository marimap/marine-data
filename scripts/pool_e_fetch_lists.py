"""r46a: plan-e fetch lists = uncapped selection minus rows already fetched (or not_in_zip).

usage: pool_e_fetch_lists.py <nocap fetch-rows.parquet> <pool-c dir> <out dir>
Sweet is ordered by sha256(item_id) so the 10k pilot is a site-representative sample; seatizen is
split into tranches S1/S2 by zip url (sha256 order, S1 = first urls until half the rows).
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

DONE = {"fetched", "not_in_zip"}
SWEET, SEA = "sweet-corals-pool", "seatizen-sessions"


def _h(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def _done(pool_c: Path, source: str) -> set[str]:
    out = set()
    for line in (pool_c / f"fetch-status-{source}.jsonl").read_text().splitlines():
        r = json.loads(line)
        if r.get("status") in DONE:
            out.add(r["item_id"])
    return out


def main(argv: list[str]) -> int:
    src, pool_c, out = Path(argv[0]), Path(argv[1]), Path(argv[2])
    out.mkdir(parents=True, exist_ok=True)
    rows = pq.read_table(src).to_pylist()
    summary: dict[str, int] = {}
    for source in (SWEET, SEA):
        done = _done(pool_c, source)
        todo = [r for r in rows if r["source_id"] == source and r["item_id"] not in done]
        summary[f"{source}:selected"] = sum(1 for r in rows if r["source_id"] == source)
        summary[f"{source}:todo"] = len(todo)
        if source == SWEET:
            todo.sort(key=lambda r: _h(r["item_id"]))
            parts = {"sweet-all": todo, "sweet-pilot": todo[:10000], "sweet-rest": todo[10000:]}
        else:
            by_url: dict[str, list[dict]] = {}
            for r in todo:
                by_url.setdefault(r["url"], []).append(r)
            s1: list[dict] = []
            s2: list[dict] = []
            for url in sorted(by_url, key=_h):
                (s1 if len(s1) * 2 < len(todo) else s2).extend(by_url[url])
            parts = {"seatizen-s1": s1, "seatizen-s2": s2}
        for name, part in parts.items():
            pq.write_table(pa.Table.from_pylist(part), out / f"{name}.parquet", compression="zstd")
            summary[name] = len(part)
    (out / "summary.json").write_text(json.dumps(summary, indent=1, sort_keys=True) + "\n")
    print(json.dumps(summary, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
