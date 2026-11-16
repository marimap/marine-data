"""Per-image low-visibility features for one pool source (r24).

RMS contrast (std of grey / 255), Laplacian variance (grey, long side 512) and saturation spread
(std of HSV saturation / 255). Writes ``POOL_DIR/lowvis-features-<source>.parquet``.
Usage: pool_lowvis_features.py POOL_DIR SOURCE_ID
"""

from __future__ import annotations

import sys
from multiprocessing import Pool
from pathlib import Path

import cv2
import pyarrow as pa
import pyarrow.parquet as pq

LONG_SIDE = 512


def features(path: str) -> tuple[float, float, float] | None:
    img = cv2.imread(path, cv2.IMREAD_COLOR)
    if img is None:
        return None
    h, w = img.shape[:2]
    k = LONG_SIDE / max(h, w)
    if k < 1:
        img = cv2.resize(img, (round(w * k), round(h * k)), interpolation=cv2.INTER_AREA)
    grey = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    sat = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)[:, :, 1]
    return (
        float(grey.std() / 255.0),
        float(cv2.Laplacian(grey, cv2.CV_64F).var()),
        float(sat.std() / 255.0),
    )


def main(pool: Path, source: str) -> int:
    rows = [
        r
        for r in pq.read_table(
            pool / "pool.parquet", columns=["image_sha256", "source_id", "image_path"]
        ).to_pylist()
        if r["source_id"] == source and r["image_path"] and (pool / r["image_path"]).is_file()
    ]
    rows.sort(key=lambda r: r["image_sha256"])
    with Pool(8) as p:
        feats = p.map(features, [str(pool / r["image_path"]) for r in rows], chunksize=64)
    keep = [(r, f) for r, f in zip(rows, feats, strict=True) if f is not None]
    table = pa.table(
        {
            "image_sha256": [r["image_sha256"] for r, _ in keep],
            "rms_contrast": [f[0] for _, f in keep],
            "laplacian_var": [f[1] for _, f in keep],
            "saturation_spread": [f[2] for _, f in keep],
        }
    )
    pq.write_table(table, pool / f"lowvis-features-{source}.parquet")
    print(f"{source}: {len(keep)} of {len(rows)} images featurised")
    return 0


if __name__ == "__main__":
    sys.exit(main(Path(sys.argv[1]), sys.argv[2]))
