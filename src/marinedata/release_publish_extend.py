"""Extend mode of ``release publish`` for a pool config already on the Hub (v1.4.0 on v1.3.0).

Allowed operations, nothing else (:func:`assert_extend`):

* ``add`` a NEW data shard under ``data/<config>/`` (a name the Hub does not have) or a new
  ``data/sources/<name>.parquet``;
* ``modify`` a file under ``provenance/<config>/``, ``README.md`` or the root ``croissant.json``;
* ``keep``: a data file the Hub already has with the same sha256 (reported, never re-uploaded).

A delete, a modify of an existing data file (same name, other bytes) and any other path are
refused. Existing data files are never touched."""

from __future__ import annotations

import hashlib
from collections.abc import Iterable, Mapping
from pathlib import Path

from .pool_card_merge import CONFIG_ID

DATA_PREFIX = f"data/{CONFIG_ID}/"
PROVENANCE_PREFIX = f"provenance/{CONFIG_ID}/"
SOURCES_PREFIX = "data/sources/"
MERGED_FILES = ("README.md", "croissant.json")


def is_extend(hub_files: Iterable[str]) -> bool:
    """True when the Hub already holds data files of the pool config."""
    return any(f.startswith(DATA_PREFIX) for f in hub_files)


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def keep_identical(path: str, src: Path, kind: str, hub_sha: Mapping[str, str]) -> str:
    """``keep`` for a data file on the Hub with the same sha256; ``modify`` (refused later) when it
    differs or the Hub gives no sha256; ``kind`` unchanged for a new name."""
    if kind != "modify":
        return kind
    return "keep" if hub_sha.get(path) == file_sha256(src) else "modify"


def hub_data_sha256(api, repo: str, revision: str, paths: Iterable[str]) -> dict[str, str]:
    """``{path: lfs sha256}`` of the Hub files (no entry when the Hub has no LFS hash)."""
    out: dict[str, str] = {}
    infos = api.get_paths_info(list(paths), repo_id=repo, repo_type="dataset", revision=revision)
    for info in infos:
        lfs = getattr(info, "lfs", None)
        sha = getattr(lfs, "sha256", None) if lfs is not None else None
        if sha:
            out[info.path] = sha
    return out


def assert_extend(ops: list, refuse) -> None:
    """``refuse(list[str])`` (raises) unless every op is one of the allowed kinds above."""
    bad = []
    for op in ops:
        p, k = op.path, op.kind
        if k == "delete":
            bad.append(f"{p}: delete")
        elif p in MERGED_FILES:
            if k != "modify":
                bad.append(f"{p}: {k} (merged into the Hub one)")
        elif p.startswith(DATA_PREFIX):
            if k == "modify":
                bad.append(f"{p}: modify of an existing data file (name collision, other bytes)")
            elif k not in ("add", "keep"):
                bad.append(f"{p}: {k}")
        elif p.startswith(SOURCES_PREFIX):
            if k != "add":
                bad.append(f"{p}: {k} (an existing sources file must not change)")
        elif p.startswith(PROVENANCE_PREFIX):
            if k not in ("add", "modify"):
                bad.append(f"{p}: {k}")
        else:
            bad.append(f"{p}: {k} outside the allowed paths")
    if bad:
        refuse([f"not additive (extend): {line}" for line in bad])
