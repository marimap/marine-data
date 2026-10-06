"""Tiny synthetic hackathon data (64x64 images, Parquet tables in the real layout) for tests."""

from __future__ import annotations

import csv
import hashlib
import io
import json
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
from PIL import Image, ImageDraw

T1_CLASSES = {
    "classes": [
        {"id": 0, "name": "HC"},
        {"id": 1, "name": "SC"},
        {"id": 2, "name": "ALGAE"},
        {"id": 3, "name": "ABIOTIC"},
    ]
}
CLASS_OF = {"T_HC1": "HC", "T_SC": "SC", "T_AL": "ALGAE", "T_SB": "ABIOTIC"}
COLORS = {
    "T_HC1": (220, 40, 40),
    "T_SC": (200, 80, 200),
    "T_AL": (30, 180, 40),
    "T_SB": (230, 220, 90),
}
SPLITS = ["train"] * 8 + ["validation"] * 2 + ["test"] * 2
SIZE = 64
ROW_GROUP = 5  # small, so the loader's row-group arithmetic is exercised


def sha(i: int, tag: str = "") -> str:
    return hashlib.sha256(f"{tag}img-{i}".encode()).hexdigest()


def _jpeg(img: Image.Image) -> bytes:
    buf = io.BytesIO()
    img.save(buf, "JPEG", quality=95)
    return buf.getvalue()


def _image(i: int, taxa: list[str]) -> tuple[Image.Image, list[tuple[int, int]]]:
    img = Image.new("RGB", (SIZE, SIZE), (10, 10, 10))
    draw = ImageDraw.Draw(img)
    h = SIZE // 2
    quads = [(0, 0), (h, 0), (0, h), (h, h)]
    for q, (qx, qy) in enumerate(quads):  # one flat-coloured quadrant per taxon
        draw.rectangle([qx, qy, qx + h - 1, qy + h - 1], fill=COLORS[taxa[(q + i) % 4]])
    box = (8, 8, 24, 20) if i % 2 == 0 else (30, 36, 56, 58)  # one fish box per image
    draw.rectangle(box, outline=(255, 255, 255), width=1)
    return img, quads


def make_package(root: Path, tag: str = "") -> dict:
    """Write ``root/data/<split>-00000-of-00001.parquet`` + ``root/t1_classes.json``; return truth."""
    (root / "data").mkdir(parents=True)
    taxa = ["T_HC1", "T_SC", "T_AL", "T_SB"]
    rows: dict[str, list[dict]] = {"train": [], "validation": [], "test": []}
    truth_points: dict[str, list[tuple[str, str]]] = {}
    h = SIZE // 2
    for i, split in enumerate(SPLITS):
        img, quads = _image(i, taxa)
        box = (8, 8, 24, 20) if i % 2 == 0 else (30, 36, 56, 58)
        image_id = sha(i, tag)
        points, truth_points[image_id] = [], []
        for q, (qx, qy) in enumerate(quads):
            taxon = taxa[(q + i) % 4]
            points.append({"x": (qx + h / 2) / SIZE, "y": (qy + h / 2) / SIZE,
                           "label": taxon, "t1_class": CLASS_OF[taxon]})  # fmt: skip
            truth_points[image_id].append((str(q), CLASS_OF[taxon]))
        rows[split].append(
            {"image_sha256": image_id, "image": {"bytes": _jpeg(img), "path": f"{tag}f{i}.jpg"},
             "source_id": "src", "split_group": f"site{i}", "split": split,
             "license": "CC-BY-NC-4.0" if tag == "n" else "CC-BY-4.0", "attribution": "Synthetic",
             "width": SIZE, "height": SIZE, "points": points,
             "boxes": [{"x_min": box[0] / SIZE, "y_min": box[1] / SIZE, "x_max": box[2] / SIZE,
                        "y_max": box[3] / SIZE, "label": "fish_a" if i % 2 == 0 else "fish_b"}]}
        )  # fmt: skip
    for split, split_rows in rows.items():
        pq.write_table(
            pa.Table.from_pylist(split_rows),
            root / "data" / f"{split}-00000-of-00001.parquet",
            row_group_size=ROW_GROUP,
        )
    (root / "t1_classes.json").write_text(json.dumps(T1_CLASSES))
    return {"points": truth_points, "n_images": len(SPLITS)}


def make_hidden_package(root: Path, n: int = 3) -> list[str]:
    """The label-free hidden-test folder: metadata.parquet + images/ + test_points.csv."""
    (root / "images").mkdir(parents=True)
    meta, pts = [], []
    for i in range(n):
        iid = f"t1h-{i + 1:05d}"
        img, _ = _image(i, list(CLASS_OF))
        img.save(root / "images" / f"{iid}.jpg", "JPEG")
        meta.append({"image_id": iid, "file_name": f"{iid}.jpg", "width": SIZE, "height": SIZE,
                     "image_sha256": sha(i, "hid"), "licence": "CC-BY-4.0",
                     "attribution": "Reef Support", "split": "test"})  # fmt: skip
        pts += [{"image_id": iid, "point_id": str(k), "x": 0.25 + 0.5 * (k % 2), "y": 0.25 + 0.5 * (k // 2)} for k in range(4)]  # fmt: skip
    pq.write_table(pa.Table.from_pylist(meta), root / "metadata.parquet")
    with open(root / "test_points.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["image_id", "point_id", "x", "y"])
        w.writeheader()
        w.writerows(pts)
    return [m["image_id"] for m in meta]
