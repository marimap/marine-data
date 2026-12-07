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

import json
import os
import re
import shutil
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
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
    """The previous release: its shards (name -> path; a stub path for a shard the folder holds
    only as a stub, see :mod:`.pool_prev_shards`) and the rows read back from them."""

    release_dir: Path
    shards: Mapping[str, Path]
    rows: tuple[ExportRow, ...]
    stubbed: Mapping[str, Mapping[str, Any]] = field(default_factory=dict)

    @property
    def shas(self) -> frozenset[str]:
        return frozenset(str(r.values["image_sha256"]) for r in self.rows)

    @property
    def real(self) -> dict[str, Path]:
        return {n: p for n, p in self.shards.items() if n not in self.stubbed}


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


def load_previous(
    prev_dir: Path | str,
    hub_verify: Callable[[str, str, str, Mapping[str, str]], None] | None = None,
) -> Previous:
    """Verify every previous shard against the previous lock and read its rows (not the images).

    A shard with no file is accepted only as a stub pinned in ``PREV_SHARDS.json``: its pin must
    equal the lock's sha256 and the Hub's LFS sha256 at the pinned tag (``hub_verify``; default the
    real Hub). Anything else missing, extra or differing raises."""
    import pyarrow.parquet as pq

    from . import pool_prev_shards as ps

    prev_dir = Path(prev_dir)
    pinned = _locked_shards(prev_dir)
    on_disk = {p.name: p for p in sorted((prev_dir / "data" / CONFIG_ID).glob(SHARD_GLOB))}
    stubs = ps.entries(prev_dir)
    extra = sorted(set(on_disk) - set(pinned))
    absent = sorted(set(pinned) - set(on_disk))
    if extra or set(absent) - set(stubs):
        raise PoolReuseError(
            f"previous lock pins {len(pinned)} shard(s), {len(on_disk)} on disk "
            f"(differing: {sorted(set(on_disk) ^ set(pinned))[:3]})"
        )
    bad = [n for n, p in on_disk.items() if sha256_file(p) != pinned[n]]
    bad += [n for n in absent if stubs[n].get("sha256") != pinned[n]]
    if bad:
        raise PoolReuseError(f"previous shard(s) do not hash to the previous lock: {bad[:3]}")
    stubbed = {n: stubs[n] for n in absent}
    try:
        if stubbed:
            ps.verify_entries(prev_dir, CONFIG_ID, hub_verify)
        stub_paths = {p.name: p for p in ps.stub_files(prev_dir, CONFIG_ID)} if stubbed else {}
    except ps.PrevShardsError as exc:
        raise PoolReuseError(str(exc)) from exc
    shards = {**on_disk, **{n: stub_paths[n] for n in absent}}
    rows: list[ExportRow] = []
    for name in sorted(shards):
        path = shards[name]
        names = [n for n in pq.read_schema(path).names if n != "image"]
        got = pq.read_table(path, columns=names).to_pylist()
        if name in stubbed and len(got) != int(stubbed[name]["rows"]):
            raise PoolReuseError(
                f"stub {name} holds {len(got)} rows, its pin says {stubbed[name]['rows']}"
            )
        rows += [ExportRow(values=v) for v in got]
    return Previous(prev_dir, shards, tuple(rows), stubbed)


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
    have = prev.shas  # a property: build the set once, not per row
    return [r for r in keep if str(r["image_sha256"]) not in have]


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
    """Hardlink the previous shards into ``out_dir`` (copy when the link is impossible). A shard
    the previous folder holds only as a stub is not linked: its stub, the manifest and the pHash of
    its rows are carried over instead (see :func:`carry_stubs`)."""
    out = []
    for name, src in sorted(prev.real.items()):
        dst = out_dir / "data" / CONFIG_ID / name
        dst.parent.mkdir(parents=True, exist_ok=True)
        if dst.exists():
            raise PoolReuseError(f"{dst} exists already: use an empty release dir")
        try:
            os.link(src, dst)
        except OSError:  # another device: a byte-identical copy (hash re-checked by the lock)
            shutil.copy2(src, dst)
        out.append(dst)
    if prev.stubbed:
        carry_stubs(prev, out_dir)
    return out


def carry_stubs(prev: Previous, out_dir: Path) -> None:
    """Copy the stubs and the manifest into ``out_dir``; write ``phash-prev.parquet`` with the pHash
    of the stub rows (from the previous ``phash.parquet`` / ``phash-prev.parquet``)."""
    import pyarrow.compute as pc
    import pyarrow.parquet as pq

    from . import pool_prev_shards as ps

    manifest = ps.read_manifest(prev.release_dir)
    kept = {**manifest, "shards": dict(prev.stubbed)}
    target = ps.stub_dir(out_dir, CONFIG_ID)
    target.mkdir(parents=True, exist_ok=True)
    stub_shas: set[str] = set()
    for name in prev.stubbed:
        shutil.copy2(prev.shards[name], target / name)
        stub_shas |= set(
            pq.read_table(prev.shards[name], columns=["image_sha256"]).column(0).to_pylist()
        )
    (out_dir / ps.MANIFEST).write_text(json.dumps(kept, indent=1, sort_keys=True) + "\n")
    tables = [
        pq.read_table(f)
        for f in (prev.release_dir / "phash.parquet", prev.release_dir / ps.PREV_PHASH)
        if f.is_file()
    ]
    if tables:
        import pyarrow as pa

        seen: set[str] = set()
        rows = []
        for t in tables:
            t = t.filter(pc.is_in(t.column("image_sha256"), value_set=pa.array(sorted(stub_shas))))
            for r in t.to_pylist():
                if r["image_sha256"] not in seen:
                    seen.add(r["image_sha256"])
                    rows.append(r)
        meta = tables[0].schema.metadata
        pq.write_table(
            pa.Table.from_pylist(rows, schema=tables[0].schema).replace_schema_metadata(meta),
            out_dir / ps.PREV_PHASH,
        )
