"""IMOS AUV second wave (ranks >= 40,000 of the wave-1 manifest): ``fetch`` and ``chain`` stages.

  pool_imos_w2.py fetch OUT_DIR [--manifest DIR] [--limit N]
  pool_imos_w2.py chain OUT_DIR [--manifest DIR] [--pool-d DIR]

``fetch`` is network only (imos-data S3, at most 4 requests/s, resumable through
``OUT_DIR/wave/fetch-status.jsonl``). ``chain`` reads that log and never touches the network:
cascade, SSCD, union-find over the new frames, dup against pool-d's kept rows, privacy,
low-vis, pool.parquet.
Both refuse unless the manifest holds exactly the 61,668 wave-2 frames."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from marinedata.pool_imos_wave_run import (
    WAVE2_FRAMES,
    WAVE2_START,
    chain_wave,
    fetch_wave,
    wave_frames,
)

HOME = Path.home() / ".cache/marinedata"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("stage", choices=["fetch", "chain"])
    ap.add_argument("out", type=Path)
    ap.add_argument("--manifest", type=Path, default=HOME / "imos-w1")
    ap.add_argument("--pool-d", type=Path, default=HOME / "pool-d/pool")
    ap.add_argument("--limit", type=int, default=None, help="fetch only the first N frames")
    a = ap.parse_args(argv)
    frames = wave_frames(a.manifest, WAVE2_START, None, WAVE2_FRAMES)
    wave = a.out / "wave"
    if a.stage == "fetch":
        rows = fetch_wave(wave, frames, limit=a.limit)
        ok = sum(1 for r in rows if r["status"] == "fetched")
        print(json.dumps({"frames": len(rows), "fetched": ok}), flush=True)
    else:
        repo = Path(__file__).resolve().parent.parent
        print(json.dumps(chain_wave(wave, repo, frames, a.pool_d), indent=1, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
