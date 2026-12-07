"""``release.lock.yaml`` of a pretrain-pool release (``kind: pool``).

A full release is locked to registry pins (:mod:`marinedata.release_lock`). A pool has no staged
source trees, so its lock pins what the pool was built from: the pool plan, ``pool.parquet`` (the
curated selection), every exported shard and the per-source licence ids. RELEASE.json carries the
sha256 of this file as ``lock_sha256`` and ``release publish`` checks it the same way as for a full
release. The file has no timestamp, so rebuilding the same inputs gives the same lock."""

from __future__ import annotations

import hashlib
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import yaml

from .release_lock import LOCK_FILE

KIND = "pool"
_LOCK_KEYS = (
    "kind", "release_id", "flavour", "configs", "plan_sha256", "pool_parquet_sha256", "shards",
    "sources",
)  # fmt: skip
_SOURCE_KEYS = ("id", "licence_id", "licence_tier", "n_images", "root_digest")


def sha256_file(path: Path | str) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def build_pool_lock(
    *,
    release_id: str,
    flavour: str,
    config: str,
    plan_file: Path | None,
    pool_parquet: Path | None,
    shards: Sequence[Path],
    sources: Sequence[Mapping[str, Any]],
    extra_shards: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    """The lock document. A missing plan or pool.parquet raises: a lock must pin them."""
    for what, path in (("pool plan", plan_file), ("pool.parquet", pool_parquet)):
        if path is None or not Path(path).is_file():
            raise FileNotFoundError(f"{what} missing: a pool lock must pin it ({path})")
    return {
        "kind": KIND,
        "release_id": release_id,
        "flavour": flavour,
        "configs": [config],
        "plan_sha256": sha256_file(plan_file),
        "pool_parquet_sha256": sha256_file(pool_parquet),
        "shards": dict(
            sorted({**(extra_shards or {}), **{p.name: sha256_file(p) for p in shards}}.items())
        ),
        "sources": [
            {k: s.get(k) for k in _SOURCE_KEYS} for s in sorted(sources, key=lambda s: s["id"])
        ],
    }


def write_pool_lock(out_dir: Path, **kwargs: Any) -> Path:
    path = Path(out_dir) / LOCK_FILE
    path.write_text(yaml.safe_dump(build_pool_lock(**kwargs), sort_keys=True))
    return path


def read_pool_lock(path: Path | str) -> dict[str, Any]:
    data = yaml.safe_load(Path(path).read_text())
    if not isinstance(data, dict) or data.get("kind") != KIND:
        raise ValueError(f"{path} is not a pool lock (kind: {KIND})")
    return data


def pool_lock_problems(path: Path | str, folder: Path | str) -> list[str]:
    """Why the lock does not describe the shards in ``folder`` (``data/<config>/*.parquet``)."""
    try:
        lock = read_pool_lock(path)
    except (OSError, ValueError, yaml.YAMLError) as exc:
        return [f"pool lock unreadable: {exc}"]
    problems = [f"pool lock lacks {k}" for k in _LOCK_KEYS if not lock.get(k)]
    config = (lock.get("configs") or ["pretrain-pool"])[0]
    on_disk = {p.name: p for p in (Path(folder) / "data" / config).glob("*.parquet")}
    pinned = lock.get("shards") or {}
    from .pool_prev_shards import entries

    held = entries(folder)  # shards held as stubs (the Hub has the bytes)
    problems += [
        f"shard {n} is pinned as a stub with another sha256 than the pool lock"
        for n, pin in sorted(held.items())
        if n in pinned and pin.get("sha256") != pinned[n]
    ]
    problems += [
        f"stub shard {n} is not pinned by the pool lock" for n in sorted(set(held) - set(pinned))
    ]
    pinned = {n: v for n, v in pinned.items() if n not in held or n in on_disk}
    if set(on_disk) != set(pinned):
        problems.append(f"pool lock pins {len(pinned)} shard(s), {len(on_disk)} on disk")
    problems += [
        f"shard {name} does not hash to the pool lock"
        for name, p in sorted(on_disk.items())
        if name in pinned and sha256_file(p) != pinned[name]
    ]
    return problems
