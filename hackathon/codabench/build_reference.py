"""Build the Codabench reference dirs from the private hidden-test labels (points.parquet).

Run by ``make_bundle.sh`` at bundle time; the outputs are git-ignored (organiser only).

  reference_t1/ and reference_t4/:  reference.csv (image_id,point_id,x,y,label), classes.json
  reference_t4/train_image_ids.txt: every training image_id (needs --train-root)
  --test-points-out:                 test_points.csv for participants (image_id,point_id,x,y in 0-1)

``label`` is the class name, or ``-1`` for an unlabelled point (the scorer ignores those).
"""

from __future__ import annotations

import argparse
import csv
import glob
import shutil
from pathlib import Path

import pyarrow.parquet as pq


def build(src: Path, classes: Path, out_dirs: list[Path], hidden_meta=None, test_points_out=None,
          train_root=None) -> dict:  # fmt: skip
    pts = pq.read_table(src / "points.parquet").to_pylist()
    rows = [
        {"image_id": p["image_id"], "point_id": str(p["point_idx"]), "x": p["x"], "y": p["y"],
         "label": p["class_name"] if p["class_id"] >= 0 else "-1"}
        for p in pts
    ]  # fmt: skip
    for d in out_dirs:
        d.mkdir(parents=True, exist_ok=True)
        with open(d / "reference.csv", "w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=["image_id", "point_id", "x", "y", "label"])
            w.writeheader()
            w.writerows(rows)
        shutil.copyfile(classes, d / "classes.json")
    n_train = 0
    if train_root:
        ids: set[str] = set()
        for f in glob.glob(str(Path(train_root) / "**" / "train-*.parquet"), recursive=True):
            ids.update(
                pq.read_table(f, columns=["image_sha256"]).column("image_sha256").to_pylist()
            )
        n_train = len(ids)
        if ids:
            (out_dirs[-1] / "train_image_ids.txt").write_text("\n".join(sorted(ids)) + "\n")
    if hidden_meta and test_points_out:
        size = {
            m["image_id"]: (m["width"], m["height"]) for m in pq.read_table(hidden_meta).to_pylist()
        }
        with open(test_points_out, "w", newline="", encoding="utf-8") as fh:
            w = csv.writer(fh)
            w.writerow(["image_id", "point_id", "x", "y"])
            for r in rows:
                wd, ht = size[r["image_id"]]
                w.writerow(
                    [r["image_id"], r["point_id"], f"{r['x'] / wd:.6f}", f"{r['y'] / ht:.6f}"]
                )
    return {"points": len(rows), "train_image_ids": n_train}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--src", required=True, help="dir with points.parquet")
    ap.add_argument("--classes", required=True, help="t1_classes.json")
    ap.add_argument(
        "--out", nargs="+", required=True, help="reference dirs; the last gets the T4 ids"
    )
    ap.add_argument("--hidden-meta", help="hidden package metadata.parquet (width, height)")
    ap.add_argument("--test-points-out")
    ap.add_argument("--train-root", help="folder holding train-*.parquet (searched recursively)")
    a = ap.parse_args(argv)
    info = build(Path(a.src), Path(a.classes), [Path(p) for p in a.out],
                 a.hidden_meta, a.test_points_out, a.train_root)  # fmt: skip
    print(f"reference built: {info}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
