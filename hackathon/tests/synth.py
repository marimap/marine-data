"""Tiny synthetic hackathon package (64x64 images, 2 shards) for loader / scorer / smoke tests."""

from __future__ import annotations

import csv
import hashlib
import io
import json
import tarfile
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
from PIL import Image, ImageDraw

T1_CLASSES = {
    "classes": [
        {"id": "HC", "name": "hard_coral", "taxa": ["T_HC1", "T_HC2"]},
        {"id": "AL", "name": "algae", "taxa": ["T_AL"]},
        {"id": "SB", "name": "sand", "taxa": ["T_SB"]},
    ]
}
COLORS = {
    "T_HC1": (220, 40, 40),
    "T_HC2": (200, 80, 40),
    "T_AL": (30, 180, 40),
    "T_SB": (230, 220, 90),
}
SPLITS = ["train"] * 8 + ["validation"] * 2 + ["test"] * 2
SIZE = 64


def sha(i: int, tag: str = "") -> str:
    return hashlib.sha256(f"{tag}img-{i}".encode()).hexdigest()


def _jpeg(img: Image.Image) -> bytes:
    buf = io.BytesIO()
    img.save(buf, "JPEG", quality=95)
    return buf.getvalue()


def _write_tar(path: Path, members: dict[str, bytes]) -> None:
    with tarfile.open(path, "w") as tf:
        for name, data in members.items():
            info = tarfile.TarInfo(name)
            info.size = len(data)
            tf.addfile(info, io.BytesIO(data))


def make_package(root: Path, tag: str = "") -> dict:
    """Write the package; return ground truth (points, boxes) for assertions."""
    (root / "shards").mkdir(parents=True)
    (root / "metadata").mkdir()
    (root / "annotations").mkdir()
    taxa = ["T_HC1", "T_AL", "T_SB", "T_HC2"]
    shard0, shard1, meta, pts_rows, box_rows, test_pts = {}, {}, [], [], [], []
    truth_points: dict[str, list[tuple[str, str]]] = {}
    for i, split in enumerate(SPLITS):
        img = Image.new("RGB", (SIZE, SIZE), (10, 10, 10))
        draw = ImageDraw.Draw(img)
        h = SIZE // 2
        quads = [(0, 0), (h, 0), (0, h), (h, h)]
        for q, (qx, qy) in enumerate(quads):  # one flat-coloured quadrant per taxon
            draw.rectangle([qx, qy, qx + h - 1, qy + h - 1], fill=COLORS[taxa[(q + i) % 4]])
        box = (8, 8, 24, 20) if i % 2 == 0 else (30, 36, 56, 58)  # one fish box per image
        draw.rectangle(box, outline=(255, 255, 255), width=1)
        data = _jpeg(img)
        stem, image_id = f"{tag}site{i}__frame", sha(i, tag)
        # shard0: member named by stem + metadata.image_member; shard1: member named by sha256
        if i % 2 == 0:
            shard0[f"{stem}.jpg"] = data
            member = f"{stem}.jpg"
        else:
            shard1[f"{image_id}.jpg"] = data
            member = None
        meta.append(
            {"image_sha256": image_id, "image_member": member, "sample_id": f"src/{stem}",
             "split": split, "split_group": f"site{i}", "source_id": "src",
             "license": "CC-BY-NC-4.0" if tag == "n" else "CC-BY-4.0", "attribution": "Synthetic", "width": SIZE, "height": SIZE}
        )  # fmt: skip
        truth_points[image_id] = []
        for q, (qx, qy) in enumerate(quads):
            x, y = (qx + h / 2) / SIZE, (qy + h / 2) / SIZE
            taxon = taxa[(q + i) % 4]
            pid = str(q)
            if split == "test":
                test_pts.append({"image_id": image_id, "point_id": pid, "x": x, "y": y})
            else:
                pts_rows.append(
                    {
                        "image_sha256": image_id,
                        "ann_id": pid,
                        "x": x,
                        "y": y,
                        "taxon_node_id": taxon,
                    }
                )
            truth_points[image_id].append((pid, taxon))
        box_rows.append(
            {"image_sha256": image_id, "x_min": box[0] / SIZE, "y_min": box[1] / SIZE,
             "x_max": box[2] / SIZE, "y_max": box[3] / SIZE,
             "taxon_node_id": "fish_a" if i % 2 == 0 else "fish_b"}
        )  # fmt: skip
    _write_tar(root / "shards" / "shard-0000.tar", shard0)
    _write_tar(root / "shards" / "shard-0001.tar", shard1)
    pq.write_table(pa.Table.from_pylist(meta), root / "metadata" / "metadata-0.parquet")
    pq.write_table(pa.Table.from_pylist(pts_rows), root / "annotations" / "points.parquet")
    pq.write_table(pa.Table.from_pylist(box_rows), root / "annotations" / "boxes.parquet")
    with open(root / "test_points.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["image_id", "point_id", "x", "y"])
        w.writeheader()
        w.writerows(test_pts)
    (root / "t1_classes.json").write_text(json.dumps(T1_CLASSES))
    return {"points": truth_points, "n_images": len(SPLITS)}
