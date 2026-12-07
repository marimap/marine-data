"""Shard-less previous releases: the Hub holds the bytes, the release dir holds a *stub* per shard.

A stub is a parquet file with the shard's name and its exact schema (so footers, split counts and
feature checks work) whose ``image`` column is all null. ``PREV_SHARDS.json`` pins, per shard, the
sha256 and size of the published file, its row count, the sha256 of the stub and the Hub tag that
holds the bytes. Anything that needs image bytes (privacy scan, pHash) must skip stubs; the pHash of
stub rows comes from ``phash-prev.parquet``; one stub row can be streamed from the Hub on demand.

The stubs are written from local shards only after every shard hashed to the Hub's LFS sha256.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

MANIFEST = "PREV_SHARDS.json"
STUB_DIR = "meta"
PREV_PHASH = "phash-prev.parquet"
IMAGE = "image"


class PrevShardsError(RuntimeError):
    """A stub, a pin or the Hub disagrees with the previous lock."""


HubVerify = Callable[[str, str, str, Mapping[str, str]], None]  # repo, tag, config, {name: sha}


def sha256_file(path: Path | str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def read_manifest(folder: Path | str) -> dict[str, Any]:
    path = Path(folder) / MANIFEST
    if not path.is_file():
        return {}
    data = json.loads(path.read_text())
    return data if isinstance(data, dict) else {}


def entries(folder: Path | str) -> dict[str, dict[str, Any]]:
    """``{shard name: pin}`` of the shards this folder holds only as stubs."""
    return dict(read_manifest(folder).get("shards") or {})


def stub_dir(folder: Path | str, config: str) -> Path:
    return Path(folder) / STUB_DIR / config


def stub_files(folder: Path | str, config: str) -> list[Path]:
    """Stub files of ``config`` that the manifest lists, sorted; a listed stub that is missing
    or does not hash to its pin raises."""
    out = []
    manifest = read_manifest(folder)
    if manifest.get("config", config) != config:
        return out
    for name, pin in sorted(entries(folder).items()):
        path = stub_dir(folder, config) / name
        if not path.is_file():
            raise PrevShardsError(f"stub {path} is missing")
        if sha256_file(path) != pin.get("stub_sha256"):
            raise PrevShardsError(f"stub {path} does not hash to {MANIFEST}")
        out.append(path)
    return out


def is_stub(path: Path | str) -> bool:
    return Path(path).parent.parent.name == STUB_DIR


def shard_bytes(path: Path | str) -> int:
    """Size of the shard as published: the pin for a stub, the file size otherwise."""
    p = Path(path)
    if is_stub(p):
        return int(entries(p.parent.parent.parent)[p.name]["bytes"])
    return p.stat().st_size


def shard_sha256(path: Path | str) -> str:
    p = Path(path)
    if is_stub(p):
        return str(entries(p.parent.parent.parent)[p.name]["sha256"])
    return sha256_file(p)


def real_and_stub_shards(folder: Path | str, config: str) -> list[Path]:
    """``<folder>/data/<config>/*.parquet`` plus the stubs, sorted by shard name."""
    real = list((Path(folder) / "data" / config).glob("*.parquet"))
    have = {p.name for p in real}
    return sorted(
        real + [s for s in stub_files(folder, config) if s.name not in have], key=lambda p: p.name
    )


def verify_hub(
    repo: str, tag: str, config: str, pinned: Mapping[str, str], api: Any = None
) -> None:
    """Every ``data/<config>/<name>`` at ``tag`` must exist with the LFS sha256 in ``pinned``."""
    from .release_publish_extend import hub_data_sha256

    if api is None:
        from huggingface_hub import HfApi

        api = HfApi()
    paths = {f"data/{config}/{n}": n for n in pinned}
    got = hub_data_sha256(api, repo, tag, list(paths))
    bad = sorted(n for p, n in paths.items() if got.get(p) != pinned[n])
    if bad:
        raise PrevShardsError(
            f"{len(bad)} shard(s) missing on {repo}@{tag} or with another sha256 (first: {bad[0]})"
        )


def verify_entries(folder: Path | str, config: str, hub_verify: HubVerify | None = None) -> None:
    """Check the stub-held shards of ``folder`` against the Hub, grouped by tag."""
    pins = entries(folder)
    if not pins:
        return
    repo = read_manifest(folder).get("repo_id")
    if not repo:
        raise PrevShardsError(f"{MANIFEST} has no repo_id")
    by_tag: dict[str, dict[str, str]] = {}
    for name, pin in pins.items():
        by_tag.setdefault(str(pin["tag"]), {})[name] = str(pin["sha256"])
    check = hub_verify or (lambda r, t, c, p: verify_hub(r, t, c, p))
    for tag, pinned in sorted(by_tag.items()):
        check(str(repo), tag, config, pinned)


def _stub_table(path: Path):
    import pyarrow as pa
    import pyarrow.parquet as pq

    schema = pq.read_schema(path)
    names = [n for n in schema.names if n != IMAGE]
    table = pq.read_table(path, columns=names)
    columns = [
        pa.nulls(table.num_rows, type=schema.field(n).type) if n == IMAGE else table.column(n)
        for n in schema.names
    ]
    return pa.Table.from_arrays(columns, schema=schema)


def write_stubs(
    release_dir: Path | str,
    config: str,
    repo_id: str,
    tag: str,
    lock_shards: Mapping[str, str],
    hub_verify: HubVerify | None = None,
) -> dict[str, Any]:
    """Verify local shards against the lock and the Hub, then write the stubs and the manifest.

    Raises on the first mismatch; nothing is deleted here."""
    import pyarrow.parquet as pq

    folder = Path(release_dir)
    data = folder / "data" / config
    local = {p.name: p for p in sorted(data.glob("*.parquet"))}
    if set(local) != set(lock_shards):
        raise PrevShardsError(f"lock pins {len(lock_shards)} shard(s), {len(local)} on disk")
    bad = [n for n, p in local.items() if sha256_file(p) != lock_shards[n]]
    if bad:
        raise PrevShardsError(f"{len(bad)} shard(s) do not hash to the lock (first: {bad[0]})")
    (hub_verify or (lambda r, t, c, p: verify_hub(r, t, c, p)))(
        repo_id, tag, config, dict(lock_shards)
    )
    out = stub_dir(folder, config)
    out.mkdir(parents=True, exist_ok=True)
    pins = {}
    for name, path in local.items():
        stub = out / name
        pq.write_table(_stub_table(path), stub, compression="zstd")
        pins[name] = {
            "sha256": lock_shards[name],
            "bytes": path.stat().st_size,
            "rows": pq.ParquetFile(path).metadata.num_rows,
            "stub_sha256": sha256_file(stub),
            "tag": tag,
        }
        if pq.ParquetFile(stub).metadata.num_rows != pins[name]["rows"]:
            raise PrevShardsError(f"stub {name} row count differs from its shard")
    manifest = {"config": config, "repo_id": repo_id, "shards": pins}
    (folder / MANIFEST).write_text(json.dumps(manifest, indent=1, sort_keys=True) + "\n")
    return manifest


def stream_one_row(repo: str, tag: str, config: str, name: str, fs: Any = None) -> dict[str, Any]:
    """One row of a Hub shard at ``tag`` (first batch only); its image bytes must hash to the row's
    ``image_sha256``. Raises on anything else."""
    import pyarrow.parquet as pq

    if fs is None:
        from huggingface_hub import HfFileSystem

        fs = HfFileSystem()
    with fs.open(f"datasets/{repo}@{tag}/data/{config}/{name}", "rb") as f:
        batch = next(pq.ParquetFile(f).iter_batches(batch_size=1), None)
    rows = batch.to_pylist() if batch is not None else []
    if not rows:
        raise PrevShardsError(f"{repo}@{tag} {name}: no row streamed")
    data = (rows[0].get(IMAGE) or {}).get("bytes")
    if not data or hashlib.sha256(data).hexdigest() != rows[0].get("image_sha256"):
        raise PrevShardsError(f"{repo}@{tag} {name}: streamed row does not hash to image_sha256")
    return {k: v for k, v in rows[0].items() if k != IMAGE}
