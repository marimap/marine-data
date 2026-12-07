"""Re-stamp ``download_host`` / ``tdm_signal`` in an assembled pool.parquet without re-embedding.

r23: tar-shard rows (empty url) were stamped host None / tdm_signal unknown; the host now comes
from the ingest spec (``pool_assemble.restamp_hosts``); sha set and digest are unchanged.
Usage: pool_restamp_tdm.py POOL_DIR
"""

from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from marinedata.pool_assemble import restamp_hosts


def main(pool: Path) -> int:
    policy_rows = json.loads((pool / "harvest-policy.json").read_text()).get("rows", [])
    policy = {r["host"]: r for r in policy_rows}
    rows = pq.read_table(pool / "pool.parquet").to_pylist()
    new = restamp_hosts(rows, policy)
    changed = sum(a["tdm_signal"] != b["tdm_signal"] for a, b in zip(rows, new, strict=True))
    pq.write_table(pa.Table.from_pylist(new), pool / "pool.parquet")
    print(f"restamped {changed} rows;", dict(Counter(r["tdm_signal"] for r in new)))
    return 0


if __name__ == "__main__":
    sys.exit(main(Path(sys.argv[1])))
