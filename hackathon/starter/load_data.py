"""Load the hackathon data (Parquet tables with embedded images) as torch Datasets.

Layout. A dataset *config* (``coral-points`` = T1, ``fish-boxes`` = T3, ...) is a folder of Parquet
files ``<split>-<n>-of-<m>.parquet``. The open repo (``reefsupport/marine-data``) and the gated
non-commercial repo (``reefsupport/marine-data-nc``) are laid out the same way. Put them side by
side under one root and the loader finds either arrangement::

    <root>/open/<config>/data/*.parquet      <root>/nc/<config>/data/*.parquet     (organiser build)
    <root>/open/data/<config>/*.parquet      <root>/nc/data/<config>/*.parquet     (hf download)
    <root>/<config>/data/*.parquet   or   <root>/data/<config>/*.parquet           (open repo only)
    <root>                                   (a folder that holds the parquet files itself)

``flavour="open"`` reads open only; ``flavour="full"`` reads open + nc (non-commercial, gated).
Columns used: ``image`` (struct bytes/path), ``image_sha256`` (= ``image_id``), ``split``,
``split_group``, ``source_id``, ``license``, ``attribution``, ``points`` (list of x, y in 0-1,
``label``, ``t1_class``) and ``boxes`` (list of ``x_min, y_min, x_max, y_max`` = normalised 0-1 corners (xyxy, origin top-left; multiply by image width/height for pixels), ``label``). Next to the files
(or one/two levels up) sits ``t1_classes.json``; it is read at run time, never hard-coded.

The hidden T1 test set is a different, label-free package: ``<dir>/metadata.parquet`` (image_id,
file_name, split, licence, attribution), ``<dir>/images/<file_name>`` and ``<dir>/test_points.csv``
(``image_id,point_id,x,y`` with x, y in 0-1). Point ``root`` at that folder and use ``split="test"``.

Splits are ``train``, ``validation`` (alias ``val``), ``test``. ``ImageRecord.repo`` says which
flavour a row came from (``open`` / ``nc``); ``license`` is per row. The images in a Parquet file
are read one row group (about 35 images) at a time and the last two groups are cached, so walk the
dataset in order (or in blocks) rather than fully shuffled.
"""

from __future__ import annotations

import csv
import io
import warnings
from collections import defaultdict
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch
from PIL import Image
from torch.utils.data import Dataset

from scoring.classes_io import read_class_spec

from .selection import apply_selection

SPLIT_ALIASES = {"val": "validation", "valid": "validation", "dev": "validation"}
FLAVOUR_REPOS = {"open": ("open",), "full": ("open", "nc")}
META_COLUMNS = (
    "image_sha256", "image_id", "split", "split_group", "source_id", "license", "licence",
    "attribution", "file_name",
)  # fmt: skip


def norm_split(name: str | None) -> str:
    s = (name or "").strip().lower()
    return SPLIT_ALIASES.get(s, s)


@dataclass(frozen=True)
class Where:
    """Where an image's bytes live: a Parquet row (``row_group`` >= 0) or a loose file."""

    path: Path
    row_group: int = -1
    row: int = 0


@dataclass(frozen=True)
class ImageRecord:
    image_id: str
    split: str
    source_id: str
    split_group: str
    license: str
    attribution: str
    where: Where
    repo: str = ""

    def open(self) -> Image.Image:
        w = self.where
        if w.row_group < 0:
            return Image.open(w.path).convert("RGB")
        data = _image_bytes(str(w.path), w.row_group).field("bytes")[w.row].as_py()
        return Image.open(io.BytesIO(data)).convert("RGB")


@lru_cache(maxsize=2)
def _image_bytes(path: str, row_group: int):
    return (
        pq.ParquetFile(path)
        .read_row_group(row_group, columns=["image"])
        .column("image")
        .combine_chunks()
    )


def _points_of(row: dict) -> list[tuple]:
    return [
        (str(j), float(p["x"]), float(p["y"]), p.get("t1_class") or None)
        for j, p in enumerate(row.get("points") or [])
    ]


def _boxes_of(row: dict) -> list[tuple]:
    return [
        (b["label"], float(b["x_min"]), float(b["y_min"]), float(b["x_max"]), float(b["y_max"]))
        for b in (row.get("boxes") or [])
    ]


def _record(row: dict, where: Where, repo: str) -> ImageRecord | None:
    image_id = row.get("image_sha256") or row.get("image_id")
    if not image_id:
        return None
    return ImageRecord(
        image_id=image_id,
        split=norm_split(row.get("split")),
        source_id=row.get("source_id") or "",
        split_group=row.get("split_group") or "",
        license=row.get("license") or row.get("licence") or "",
        attribution=row.get("attribution") or "",
        where=where,
        repo=repo,
    )


def _load_folder_package(root: Path, repo: str):
    """The label-free hidden-test package: metadata.parquet + images/ + test_points.csv."""
    records, points = [], defaultdict(list)
    for row in pq.read_table(root / "metadata.parquet").to_pylist():
        rec = _record(
            {"split": "test", **row, "image_sha256": None},
            Where(root / "images" / row["file_name"]),
            repo,
        )
        if rec:
            records.append(rec)
    test_csv = root / "test_points.csv"
    if test_csv.exists():
        with open(test_csv, newline="", encoding="utf-8-sig") as fh:
            for r in csv.DictReader(fh):
                points[r["image_id"]].append((r["point_id"], float(r["x"]), float(r["y"]), None))
    return records, dict(points), {}


def load_package(folder: str | Path, repo: str = ""):
    """``(records, points, boxes)`` of one folder of Parquet files (or a hidden-test folder).

    ``points``: image_id -> [(point_id, x, y, t1_class|None)]; ``boxes``: image_id ->
    [(label, x0, y0, x1, y1)]. Only metadata and annotations are read here, never the pixels.
    """
    folder = Path(folder)
    if (folder / "metadata.parquet").exists() and (folder / "images").is_dir():
        return _load_folder_package(folder, repo)
    files = sorted(folder.glob("*.parquet"))
    if not files:
        raise FileNotFoundError(f"{folder}: no *.parquet files")
    records: list[ImageRecord] = []
    points: dict[str, list] = {}
    boxes: dict[str, list] = {}
    for path in files:
        pf = pq.ParquetFile(path)
        names = set(pf.schema_arrow.names)
        cols = [c for c in (*META_COLUMNS, "points", "boxes") if c in names]
        starts = np.cumsum(
            [0, *(pf.metadata.row_group(i).num_rows for i in range(pf.num_row_groups))]
        )
        for i, row in enumerate(pf.read(columns=cols).to_pylist()):
            rg = int(np.searchsorted(starts, i, side="right") - 1)
            rec = _record(row, Where(path, rg, i - int(starts[rg])), repo)
            if rec is None:
                continue
            records.append(rec)
            if row.get("points"):
                points[rec.image_id] = _points_of(row)
            if row.get("boxes"):
                boxes[rec.image_id] = _boxes_of(row)
    return records, points, boxes


def crop_patch(img: Image.Image, x: float, y: float, size: int, out_size: int | None = None):
    """Square ``size``-px patch centred on normalised (x, y); black outside the image."""
    cx, cy, h = x * img.width, y * img.height, size / 2
    patch = img.crop((round(cx - h), round(cy - h), round(cx + h), round(cy + h)))
    return patch.resize((out_size, out_size), Image.BILINEAR) if out_size else patch


def to_tensor(img: Image.Image) -> torch.Tensor:
    arr = np.asarray(img, dtype=np.float32) / 255.0
    return torch.from_numpy(arr).permute(2, 0, 1).contiguous()


def resolve_package(
    root: str | Path, config: str | None, flavour: str = "open"
) -> list[tuple[str, Path]]:
    """Folders to read, as ``(repo, dir)``: ``open`` (flavour open) or ``open`` + ``nc`` (full)."""
    root = Path(root)
    if flavour not in FLAVOUR_REPOS:
        raise ValueError(f"flavour must be 'open' or 'full', got {flavour!r}")

    def has_data(d: Path) -> bool:
        return d.is_dir() and (any(d.glob("*.parquet")) or (d / "metadata.parquet").exists())

    def find(base: Path) -> Path | None:
        cands = [base / config / "data", base / "data" / config] if config else []
        cands += [base / "data", base]
        return next((c for c in cands if has_data(c)), None)

    found = [(r, d) for r in FLAVOUR_REPOS[flavour] if (d := find(root / r)) is not None]
    if flavour == "full" and len(found) == 1:
        warnings.warn(f"{root}: flavour='full' but only {found[0][0]!r} was found", stacklevel=3)
    if found:
        return found
    if (d := find(root)) is not None:
        return [("", d)]
    raise FileNotFoundError(f"{root}: no data for config={config!r} flavour={flavour!r}")


def _merge(parts: list[dict[str, list]]) -> dict[str, list]:
    out: dict[str, list] = {}
    for part in parts:
        for key, items in part.items():
            out[key] = [*out.get(key, []), *items]
    return out


def _find_classes(root: Path, dirs: list[Path], name: str, given) -> Path | None:
    if given:
        return Path(given)
    near = [p for d in dirs for p in (d, d.parent, d.parent.parent)]
    for folder in [*near, root]:
        if (folder / name).exists():
            return folder / name
    return None


class _Base(Dataset):
    def __init__(self, root: str | Path, split: str, config: str | None, flavour: str):
        self.root, self.config, self.flavour = Path(root), config, flavour
        self.split = norm_split(split)
        self.package = resolve_package(self.root, config, flavour)
        self.dirs = [d for _, d in self.package]
        loaded = [load_package(d, repo) for repo, d in self.package]
        self.all_records = [r for recs, _, _ in loaded for r in recs]
        self._points = _merge([p for _, p, _ in loaded])
        self._boxes = _merge([b for _, _, b in loaded])
        self.records = [r for r in self.all_records if r.split == self.split]
        if not self.records:
            raise ValueError(f"{self.root}: no images in split {self.split!r}")

    def __len__(self) -> int:
        return len(self.records)


class T1ImageDataset(_Base):
    """One item per image: ``image_id``, PIL ``image``, ``xy`` (N,2 in 0-1), ``point_ids``, ``labels``.

    ``labels`` holds class indices (-1 = unlabelled or unmapped). Images without points are dropped.
    ``config``/``flavour`` pick the data (T1 = ``coral-points``; ``open`` or ``full``). ``selection``
    (T4 ``selection.csv`` rows) edits the labelled points; see ``starter.selection``.
    """

    def __init__(
        self, root, split, classes_path=None, selection=None, config="coral-points", flavour="open"
    ):
        super().__init__(root, split, config, flavour)
        path = _find_classes(self.root, self.dirs, "t1_classes.json", classes_path)
        if path is None:
            raise FileNotFoundError("t1_classes.json not found; pass the class file path")
        self.class_names, _ = read_class_spec(path)
        self.class_to_idx = {c: i for i, c in enumerate(self.class_names)}
        points = self._points
        if selection is not None and self.split != "test":
            points = apply_selection(points, selection)
        self.points = points
        self.records = [r for r in self.records if points.get(r.image_id)]

    def __getitem__(self, i: int) -> dict:
        rec = self.records[i]
        pts = self.points[rec.image_id]
        labels = [self.class_to_idx.get(p[3], -1) if p[3] else -1 for p in pts]
        return {
            "image_id": rec.image_id,
            "image": rec.open(),
            "point_ids": [p[0] for p in pts],
            "xy": np.array([[p[1], p[2]] for p in pts], dtype=np.float32),
            "labels": np.array(labels, dtype=np.int64),
        }


class T1PointDataset(Dataset):
    """One item per labelled point: ``(patch tensor [3,P,P], class index, image_id)``."""

    def __init__(self, images: T1ImageDataset, patch_px: int = 112, out_px: int = 112):
        self.images, self.patch_px, self.out_px = images, patch_px, out_px
        self.index = [
            (i, j)
            for i, rec in enumerate(images.records)
            for j, p in enumerate(images.points[rec.image_id])
            if p[3] in images.class_to_idx
        ]

    def __len__(self) -> int:
        return len(self.index)

    def __getitem__(self, k: int):
        i, j = self.index[k]
        rec = self.images.records[i]
        pid, x, y, label = self.images.points[rec.image_id][j]
        patch = crop_patch(rec.open(), x, y, self.patch_px, self.out_px)
        return to_tensor(patch), self.images.class_to_idx[label], rec.image_id


class T3DetectionDataset(_Base):
    """torchvision detection format: ``(image tensor, target)`` with xyxy pixel boxes.

    ``target``: ``boxes`` float32 (N,4), ``labels`` int64 (N, 1-based; 0 is background),
    ``image_id`` str. T3 = ``config="fish-boxes"``. ``class_names`` come from ``t3_classes.json`` or,
    failing that, the sorted labels seen in the train boxes. Images without boxes are kept (empty
    target) unless ``drop_empty``.
    """

    def __init__(
        self, root, split, classes_path=None, drop_empty=False, config="fish-boxes", flavour="open"
    ):
        super().__init__(root, split, config, flavour)
        path = _find_classes(self.root, self.dirs, "t3_classes.json", classes_path)
        if path is not None and path.exists():
            self.class_names, t2c = read_class_spec(path)
            self.boxes = {
                k: [(t2c.get(b[0], b[0]), *b[1:]) for b in v] for k, v in self._boxes.items()
            }
        else:
            self.boxes = self._boxes
            train_ids = {r.image_id for r in self.all_records if r.split == "train"}
            self.class_names = sorted(
                {b[0] for img, bs in self.boxes.items() if img in train_ids for b in bs}
            )
        self.class_to_idx = {c: i + 1 for i, c in enumerate(self.class_names)}
        if drop_empty:
            self.records = [r for r in self.records if self.boxes.get(r.image_id)]

    def __getitem__(self, i: int):
        rec = self.records[i]
        img = rec.open()
        w, h = img.size
        known = [b for b in self.boxes.get(rec.image_id, []) if b[0] in self.class_to_idx]
        boxes = np.array(
            [[b[1] * w, b[2] * h, b[3] * w, b[4] * h] for b in known], dtype=np.float32
        )
        target = {
            "boxes": torch.from_numpy(boxes.reshape(-1, 4)),
            "labels": torch.tensor([self.class_to_idx[b[0]] for b in known], dtype=torch.int64),
            "image_id": rec.image_id,
        }
        return to_tensor(img), target


def collate_detection(batch):
    return tuple(zip(*batch, strict=True))
