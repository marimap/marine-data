"""Load the hackathon package (WebDataset shards + metadata/annotation parquet) as torch Datasets.

Package layout. A dataset *config* (``coral-points`` = T1, ``fish-boxes`` = T3, ``seagrass``, ...) lives
in a *flavour* folder: ``<root>/open/<config>`` (open licences, commercial use OK) and ``<root>/nc/<config>``
(non-commercial, gated). ``flavour="open"`` reads open only; ``flavour="full"`` reads open + nc. A bare
``<root>`` that holds ``shards/`` itself also works. Inside one config folder::

    shards/*.tar                 WebDataset tars: <stem>.jpg|png (+ <stem>.json sidecar, unused)
    metadata/*.parquet           v2 sample schema; used: image_sha256, image_member, sample_id,
                                 split, split_group, source_id, license, attribution, width, height
    annotations/points.parquet   T1 labels: image_sha256, x, y (0-1), taxon_node_id (or t1_class)
    annotations/boxes.parquet    T3 labels: image_sha256, x_min..y_max (0-1), taxon_node_id
    test_points.csv              T1 test inputs, no labels: image_id,point_id,x,y  (x,y in 0-1)
    t1_classes.json              the T1 class list (read at run time, never hard-coded)
    t3_classes.json              optional; else the T3 classes are the labels seen in train boxes

``image_id`` is the image's sha256. Splits are ``train``, ``validation`` (alias ``val``), ``test``.
``ImageRecord.repo`` says which flavour folder a row came from (``open`` / ``nc``); ``license`` is per row.
"""

from __future__ import annotations

import csv
import tarfile
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path, PurePosixPath

import numpy as np
import pyarrow.parquet as pq
import torch
from PIL import Image
from torch.utils.data import Dataset

from scoring.classes_io import read_class_spec

from .selection import apply_selection

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp"}
SPLIT_ALIASES = {"val": "validation", "valid": "validation", "dev": "validation"}
METADATA_COLUMNS = (
    "image_sha256", "image_member", "sample_id", "split", "split_group",
    "source_id", "license", "attribution", "width", "height",
)  # fmt: skip


def norm_split(name: str | None) -> str:
    s = (name or "").strip().lower()
    return SPLIT_ALIASES.get(s, s)


@dataclass(frozen=True)
class Member:
    tar: Path
    offset: int
    size: int


@dataclass(frozen=True)
class ImageRecord:
    image_id: str
    split: str
    source_id: str
    split_group: str
    license: str
    attribution: str
    member: Member
    repo: str = ""

    def open(self) -> Image.Image:
        with open(self.member.tar, "rb") as fh:
            fh.seek(self.member.offset)
            data = fh.read(self.member.size)
        import io

        return Image.open(io.BytesIO(data)).convert("RGB")


def index_shards(root: str | Path) -> dict[str, Member]:
    """Map tar-member stem -> byte range. Reads tar headers only."""
    out: dict[str, Member] = {}
    for tar_path in sorted((Path(root) / "shards").glob("*.tar")):
        with tarfile.open(tar_path) as tf:
            for m in tf:
                name = PurePosixPath(m.name).name
                if not m.isfile() or ".mask." in name:
                    continue
                stem, dot, ext = name.partition(".")
                if dot and f".{ext.lower()}" in IMAGE_EXTS:
                    out[stem] = Member(tar_path, m.offset_data, m.size)
    return out


def load_images(root: str | Path, repo: str = "") -> list[ImageRecord]:
    """One record per metadata row whose image bytes are present in a shard."""
    root = Path(root)
    members = index_shards(root)
    records: list[ImageRecord] = []
    for path in sorted((root / "metadata").glob("*.parquet")):
        schema_names = set(pq.read_schema(path).names)
        cols = [c for c in METADATA_COLUMNS if c in schema_names]
        for row in pq.read_table(path, columns=cols).to_pylist():
            member_stem = (
                PurePosixPath(row["image_member"]).name.partition(".")[0]
                if row.get("image_member")
                else None
            )
            sample_stem = (row.get("sample_id") or "").split("/")[-1] or None
            sha = row.get("image_sha256")
            member = next(
                (members[k] for k in (member_stem, sha, sample_stem) if k and k in members), None
            )
            image_id = sha or member_stem or sample_stem
            if member is None or not image_id:
                continue
            records.append(
                ImageRecord(
                    image_id=image_id,
                    split=norm_split(row.get("split")),
                    source_id=row.get("source_id") or "",
                    split_group=row.get("split_group") or "",
                    license=row.get("license") or "",
                    attribution=row.get("attribution") or "",
                    member=member,
                    repo=repo,
                )
            )
    if not records:
        raise FileNotFoundError(f"{root}: no metadata rows matched an image in shards/*.tar")
    return records


def _read_table(path: Path, wanted: tuple[str, ...]) -> list[dict]:
    names = set(pq.read_schema(path).names)
    return pq.read_table(path, columns=[c for c in wanted if c in names]).to_pylist()


def _image_key(row: dict) -> str:
    return row.get("image_sha256") or row.get("image_id") or ""


def read_points(root: str | Path, taxon_to_class: dict[str, str]) -> dict[str, list[tuple]]:
    """image_id -> [(point_id, x, y, class_name|None)]; annotations first, then test_points.csv."""
    root = Path(root)
    out: dict[str, list[tuple]] = defaultdict(list)
    path = root / "annotations" / "points.parquet"
    if path.exists():
        cols = (
            "image_sha256",
            "image_id",
            "point_id",
            "ann_id",
            "x",
            "y",
            "taxon_node_id",
            "t1_class",
        )
        for i, r in enumerate(_read_table(path, cols)):
            label = r.get("t1_class") or taxon_to_class.get(str(r.get("taxon_node_id")))
            pid = str(r.get("point_id") or r.get("ann_id") or i)
            out[_image_key(r)].append((pid, float(r["x"]), float(r["y"]), label))
    test_csv = root / "test_points.csv"
    if test_csv.exists():
        with open(test_csv, newline="", encoding="utf-8-sig") as fh:
            for r in csv.DictReader(fh):
                out[r["image_id"]].append((r["point_id"], float(r["x"]), float(r["y"]), None))
    return dict(out)


def read_boxes(
    root: str | Path, taxon_to_class: dict[str, str] | None = None
) -> dict[str, list[tuple]]:
    """image_id -> [(label, x0, y0, x1, y1)] with coordinates normalised to 0-1."""
    path = Path(root) / "annotations" / "boxes.parquet"
    out: dict[str, list[tuple]] = defaultdict(list)
    if not path.exists():
        return {}
    cols = (
        "image_sha256",
        "image_id",
        "x_min",
        "y_min",
        "x_max",
        "y_max",
        "taxon_node_id",
        "t3_class",
    )
    for r in _read_table(path, cols):
        label = r.get("t3_class") or str(r.get("taxon_node_id"))
        label = (taxon_to_class or {}).get(label, label)
        out[_image_key(r)].append((label, r["x_min"], r["y_min"], r["x_max"], r["y_max"]))
    return dict(out)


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
    """Config folders to read, as ``(repo, dir)``: ``open`` (flavour open) or ``open`` + ``nc`` (full)."""
    root = Path(root)
    if flavour not in ("open", "full"):
        raise ValueError(f"flavour must be 'open' or 'full', got {flavour!r}")
    repos = ("open",) if flavour == "open" else ("open", "nc")
    found = [(r, root / r / config) for r in repos if config and (root / r / config).is_dir()]
    if found:
        return found
    if config and (root / config).is_dir():
        return [("", root / config)]
    if (root / "shards").is_dir() or (root / "metadata").is_dir():
        return [("", root)]  # a bare package folder
    raise FileNotFoundError(f"{root}: no package for config={config!r} flavour={flavour!r}")


def _merge(parts: list[dict[str, list]]) -> dict[str, list]:
    out: dict[str, list] = {}
    for part in parts:
        for key, items in part.items():
            out[key] = [*out.get(key, []), *items]
    return out


def _find_classes(root: Path, dirs: list[Path], name: str, given) -> Path | None:
    if given:
        return Path(given)
    for d in [*dirs, root]:
        if (d / name).exists():
            return d / name
    return None


class _Base(Dataset):
    def __init__(self, root: str | Path, split: str, config: str | None, flavour: str):
        self.root, self.config, self.flavour = Path(root), config, flavour
        self.split = norm_split(split)
        self.package = resolve_package(self.root, config, flavour)
        self.dirs = [d for _, d in self.package]
        self.all_records = [r for repo, d in self.package for r in load_images(d, repo)]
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
        self.class_names, taxon_to_class = read_class_spec(path)
        self.class_to_idx = {c: i for i, c in enumerate(self.class_names)}
        points = _merge([read_points(d, taxon_to_class) for d in self.dirs])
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
            self.boxes = _merge([read_boxes(d, t2c) for d in self.dirs])
        else:
            self.boxes = _merge([read_boxes(d) for d in self.dirs])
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
