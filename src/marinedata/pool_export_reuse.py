"""Reuse-shards mode of the ``pretrain-pool`` build (v1.3.0 -> v1.4.0, extend-mode publish).

The previous release's shards are already on the Hub; a rebuild would reshuffle every row and
none would stay byte-identical. Here the previous release dir (``data/pretrain-pool/*.parquet`` +
``release.lock.yaml``) is the base:

* every previous shard is checked against the previous lock's per-shard sha256 (a mismatch, a
  missing or an extra shard raises) and then HARDLINKED into the new release dir unchanged;
* the previous rows are read back from those shards (no image bytes) and must all still be in the
  new selection (a dropped row raises: records never silently disappear);
* only the selected rows that are not in the previous release are exported, into NEW shards named
  ``train-<tag>-NNNNN-of-MMMMM.parquet`` (``<tag>`` = the release id without dots, e.g. ``v140``).
  The name never collides with ``train-NNNNN-of-MMMMM`` and still matches the Hub config's
  ``data/pretrain-pool/train-*.parquet`` pattern;
* the lock, RELEASE.json, README and ATTRIBUTION then cover old + new shards: each row sits in
  exactly one shard and the union of the rows is the selection.
"""

from __future__ import annotations

import os
import re
import shutil
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from .hf_parquet import ExportRow
from .pool_lock import sha256_file

CONFIG_ID = "pretrain-pool"
SHARD_GLOB = "*.parquet"


class PoolReuseError(RuntimeError):
    """The previous release cannot be reused as it is (hash mismatch, dropped rows, collision)."""


@dataclass(frozen=True)
class Previous:
    """The previous release: its shards (name -> path) and the rows read back from them."""

    release_dir: Path
    shards: Mapping[str, Path]
    rows: tuple[ExportRow, ...]

    @property
    def shas(self) -> frozenset[str]:
        return frozenset(str(r.values["image_sha256"]) for r in self.rows)


def release_tag(release_id: str) -> str:
    """``v1.4.0`` -> ``v140`` (a file-name-safe tag); anything without digits raises."""
    tag = re.sub(r"[^0-9A-Za-z]", "", release_id)
    if not re.search(r"\d", tag):
        raise PoolReuseError(f"release id {release_id!r} gives no shard tag")
    return tag if tag.startswith("v") else f"v{tag}"


def _locked_shards(prev_dir: Path) -> dict[str, str]:
    from .release_lock import LOCK_FILE

    lock_path = prev_dir / LOCK_FILE
    if not lock_path.is_file():
        raise PoolReuseError(f"previous release has no {LOCK_FILE}: {prev_dir}")
    lock = yaml.safe_load(lock_path.read_text())
    pinned = (lock or {}).get("shards") if isinstance(lock, dict) else None
    if not pinned:
        raise PoolReuseError(f"{lock_path} pins no shards")
    return dict(pinned)


def load_previous(prev_dir: Path | str) -> Previous:
    """Verify every previous shard against the previous lock and read its rows (not the images)."""
    import pyarrow.parquet as pq

    prev_dir = Path(prev_dir)
    pinned = _locked_shards(prev_dir)
    on_disk = {p.name: p for p in sorted((prev_dir / "data" / CONFIG_ID).glob(SHARD_GLOB))}
    if set(on_disk) != set(pinned):
        raise PoolReuseError(
            f"previous lock pins {len(pinned)} shard(s), {len(on_disk)} on disk "
            f"(differing: {sorted(set(on_disk) ^ set(pinned))[:3]})"
        )
    bad = [n for n, p in on_disk.items() if sha256_file(p) != pinned[n]]
    if bad:
        raise PoolReuseError(f"previous shard(s) do not hash to the previous lock: {bad[:3]}")
    rows: list[ExportRow] = []
    for path in on_disk.values():
        names = [n for n in pq.read_schema(path).names if n != "image"]
        rows += [ExportRow(values=v) for v in pq.read_table(path, columns=names).to_pylist()]
    return Previous(prev_dir, on_disk, tuple(rows))


def split_selection(keep: Sequence[Mapping[str, Any]], prev: Previous) -> list[Mapping[str, Any]]:
    """The selected rows that are not in the previous release. Raises when a previous row is no
    longer selected, or a previous image sha256 appears twice."""
    shas = [str(r.values["image_sha256"]) for r in prev.rows]
    if len(shas) != len(set(shas)):
        raise PoolReuseError("previous release holds an image_sha256 more than once")
    selected = {str(r["image_sha256"]) for r in keep}
    lost = sorted(prev.shas - selected)
    if lost:
        raise PoolReuseError(
            f"{len(lost)} previous row(s) are not in the new selection (first: {lost[0]}); "
            "a reuse build only extends"
        )
    return [r for r in keep if str(r["image_sha256"]) not in prev.shas]


def rename_new(plans: Sequence[Any], tag: str, taken: Sequence[str]) -> list[tuple[str, Any]]:
    """``(new name, plan)`` with ``train-NNNNN-of-MMMMM`` -> ``train-<tag>-NNNNN-of-MMMMM``."""
    out = []
    for plan in plans:
        name = re.sub(r"/train-(\d{5}-of-\d{5})\.parquet$", rf"/train-{tag}-\1.parquet", plan.name)
        if name == plan.name:
            raise PoolReuseError(f"unexpected shard name {plan.name}")
        if Path(name).name in taken:
            raise PoolReuseError(f"new shard {name} collides with a previous shard")
        out.append((name, plan))
    return out


def link_previous(prev: Previous, out_dir: Path) -> list[Path]:
    """Hardlink the previous shards into ``out_dir`` (copy when the link is impossible)."""
    out = []
    for name, src in sorted(prev.shards.items()):
        dst = out_dir / "data" / CONFIG_ID / name
        dst.parent.mkdir(parents=True, exist_ok=True)
        if dst.exists():
            raise PoolReuseError(f"{dst} exists already: use an empty release dir")
        try:
            os.link(src, dst)
        except OSError:  # another device: a byte-identical copy (hash re-checked by the lock)
            shutil.copy2(src, dst)
        out.append(dst)
    return out
