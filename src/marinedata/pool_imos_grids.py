"""Numbered contact grids of an audit sample (r35): a reviewer gives one verdict per tile number.

Tiles show the number only (blind: no kept/dropped, no reason); the index TSV maps tile -> row."""

from __future__ import annotations

import csv
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

INDEX_COLUMNS = ("tile", "grid", "item_id", "id", "group", "excluded_reason", "relative_path")
MAX_BYTES = 2_000_000


def _save_under(sheet: Any, path: Path, max_bytes: int) -> int:
    for q in (80, 72, 64, 56, 48, 40):
        sheet.save(path, quality=q, optimize=True)
        if path.stat().st_size <= max_bytes:
            break
    size = path.stat().st_size
    if size > max_bytes:
        raise ValueError(f"{path}: {size} bytes at quality 40 (> {max_bytes})")
    return size


def write_grids(
    sample: Sequence[Mapping[str, Any]],
    pool_dir: Path,
    out_dir: Path,
    ids: Mapping[str, str],
    *,
    per_grid: int = 50,
    cols: int = 10,
    tile: int = 190,
    prefix: str = "r35-audit-grid",
    max_bytes: int = MAX_BYTES,
) -> list[Path]:
    """Write ``<prefix>-NN.jpg`` (<= ``per_grid`` tiles each, numbered from 1 across grids) and
    ``<prefix>-index.tsv``. ``ids`` maps item_id (image sha256) -> the row id."""
    from PIL import Image, ImageDraw

    out_dir.mkdir(parents=True, exist_ok=True)
    paths: list[Path] = []
    index: list[dict[str, Any]] = []
    for g, lo in enumerate(range(0, len(sample), per_grid), start=1):
        chunk = sample[lo : lo + per_grid]
        rows = (len(chunk) + cols - 1) // cols
        sheet = Image.new("RGB", (cols * tile, rows * tile), "white")
        draw = ImageDraw.Draw(sheet)
        for j, r in enumerate(chunk):
            n = lo + j + 1
            x, y = (j % cols) * tile, (j // cols) * tile
            with Image.open(pool_dir / str(r["relative_path"])) as im:
                im = im.convert("RGB")
                im.thumbnail((tile - 2, tile - 2))
                sheet.paste(im, (x + 1, y + 1))
            label = str(n)
            draw.rectangle([x + 1, y + 1, x + 8 * len(label) + 6, y + 14], fill="black")
            draw.text((x + 4, y + 2), label, fill="yellow")
            index.append(
                {
                    "tile": n,
                    "grid": g,
                    "item_id": r["item_id"],
                    "id": ids.get(str(r["item_id"]), ""),
                    "group": r["group"],
                    "excluded_reason": r.get("excluded_reason") or "",
                    "relative_path": r["relative_path"],
                }
            )
        path = out_dir / f"{prefix}-{g:02d}.jpg"
        _save_under(sheet, path, max_bytes)
        paths.append(path)
    with (out_dir / f"{prefix}-index.tsv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=INDEX_COLUMNS, delimiter="\t")
        w.writeheader()
        w.writerows(index)
    return paths
