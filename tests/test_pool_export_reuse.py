"""Reuse-shards pool build (v1.3.0 -> v1.4.0): old shards hardlinked, only new rows exported."""

from __future__ import annotations

import fnmatch
import json
import os
import re

import pyarrow.parquet as pq
import pytest

from marinedata.gates.pool_config import PoolConfig
from marinedata.pool_export import PoolExportError, build_pool_config
from marinedata.pool_export_reuse import PoolReuseError, release_tag
from marinedata.pool_lock import pool_lock_problems
from marinedata.release_publish_extend import assert_extend, file_sha256
from marinedata.release_publish_pool import _refuse, plan_ops
from tests.test_pool_export import _make_pool

CFG = PoolConfig(audit_min_source_rows=1000)
OLD_N, NEW_N = 12, 20


def _two_builds(tmp_path):
    pool1, pool2 = tmp_path / "pool1", tmp_path / "pool2"
    _make_pool(pool1, n=OLD_N)
    _make_pool(pool2, n=NEW_N)  # same images for i < OLD_N: a strict superset
    out1, out2 = tmp_path / "v130", tmp_path / "v140"
    build_pool_config(pool1, out1, CFG, release_id="v1.3.0")
    res = build_pool_config(pool2, out2, CFG, release_id="v1.4.0", reuse_dir=out1)
    return out1, out2, res


def _shas(folder):
    out = []
    for p in sorted((folder / "data" / "pretrain-pool").glob("*.parquet")):
        out += pq.read_table(p, columns=["image_sha256"]).column(0).to_pylist()
    return out


def test_release_tag() -> None:
    assert release_tag("v1.4.0") == "v140" and release_tag("1.4.0") == "v140"
    with pytest.raises(PoolReuseError):
        release_tag("pool")


def test_old_shards_are_hardlinked_new_ones_are_named_apart(tmp_path) -> None:
    out1, out2, res = _two_builds(tmp_path)
    old = sorted((out1 / "data" / "pretrain-pool").glob("*.parquet"))
    for p in old:
        q = out2 / "data" / "pretrain-pool" / p.name
        assert os.stat(p).st_ino == os.stat(q).st_ino and file_sha256(p) == file_sha256(q)
    new = [p for p in res.shards if p.name not in {o.name for o in old}]
    assert new and all(re.fullmatch(r"train-v140-\d{5}-of-\d{5}\.parquet", p.name) for p in new)
    assert all(fnmatch.fnmatch(p.name, "train-*.parquet") for p in res.shards)


def test_rows_partition_the_selection_and_lock_covers_all_shards(tmp_path) -> None:
    _out1, out2, res = _two_builds(tmp_path)
    shas = _shas(out2)
    assert len(shas) == len(set(shas)) == NEW_N == res.n_rows
    assert not set(_shas(tmp_path / "v130")) - set(shas)
    assert pool_lock_problems(out2 / "release.lock.yaml", out2) == []
    assert json.loads((out2 / "RELEASE.json").read_text())["release"] == "v1.4.0"
    sources = pq.read_table(next((out2 / "data" / "sources").glob("*.parquet"))).to_pylist()
    assert sorted(r["source_id"] for r in sources) == ["a", "b", "c"]
    assert sum(r["n_images"] for r in sources) == NEW_N


def test_a_tampered_previous_shard_is_refused(tmp_path) -> None:
    pool1, pool2 = tmp_path / "pool1", tmp_path / "pool2"
    _make_pool(pool1, n=OLD_N)
    _make_pool(pool2, n=NEW_N)
    out1 = tmp_path / "v130"
    build_pool_config(pool1, out1, CFG, release_id="v1.3.0")
    shard = next((out1 / "data" / "pretrain-pool").glob("*.parquet"))
    shard.write_bytes(shard.read_bytes() + b"x")
    with pytest.raises(PoolReuseError, match="do not hash"):
        build_pool_config(pool2, tmp_path / "v140", CFG, release_id="v1.4.0", reuse_dir=out1)


def test_a_dropped_previous_row_and_an_empty_extension_are_refused(tmp_path) -> None:
    pool1, pool_small = tmp_path / "pool1", tmp_path / "small"
    _make_pool(pool1, n=OLD_N)
    _make_pool(pool_small, n=OLD_N - 3)
    out1 = tmp_path / "v130"
    build_pool_config(pool1, out1, CFG, release_id="v1.3.0")
    with pytest.raises(PoolReuseError, match="not in the new selection"):
        build_pool_config(pool_small, tmp_path / "x", CFG, release_id="v1.4.0", reuse_dir=out1)
    with pytest.raises(PoolExportError, match="no row beyond"):
        build_pool_config(pool1, tmp_path / "y", CFG, release_id="v1.4.0", reuse_dir=out1)


def test_old_shards_are_kept_not_uploaded_and_the_guard_accepts_the_plan(tmp_path) -> None:
    _out1, out2, _res = _two_builds(tmp_path)
    old = {p.name: file_sha256(p) for p in (out1 / "data" / "pretrain-pool").glob("*.parquet")}
    hub_files = {f"data/pretrain-pool/{n}" for n in old} | {
        "README.md",
        "croissant.json",
        "provenance/pretrain-pool/GATES.json",
    }
    hub_sha = {f"data/pretrain-pool/{n}": s for n, s in old.items()}
    (out2 / "GATES.json").write_text("{}")
    (out2 / "croissant.json").write_text("{}")
    ops = plan_ops(out2, out2, hub_files, "r", "{}", hub_sha)
    kinds = {o.path: o.kind for o in ops}
    assert all(kinds[f"data/pretrain-pool/{n}"] == "keep" for n in old)
    new = [k for k in kinds if "train-v140-" in k]
    assert new and all(kinds[k] == "add" for k in new)
    assert any(k.startswith("data/sources/") and v == "add" for k, v in kinds.items())
    assert_extend(ops, _refuse)


def test_refresh_provenance_keeps_every_shard_and_adds_no_row(tmp_path) -> None:
    _out1, out2, _res = _two_builds(tmp_path)
    pool2, out3 = tmp_path / "pool2", tmp_path / "v140-refresh"
    res = build_pool_config(pool2, out3, CFG, release_id="v1.4.0", reuse_dir=out2, refresh=True)
    assert res.n_rows == NEW_N
    assert _shas(out3) == _shas(out2)
    for p in (out2 / "data" / "pretrain-pool").glob("*.parquet"):
        assert (out3 / "data" / "pretrain-pool" / p.name).read_bytes() == p.read_bytes()
    assert (out3 / "CARD_SECTION.md").is_file() and (out3 / "release.lock.yaml").is_file()
