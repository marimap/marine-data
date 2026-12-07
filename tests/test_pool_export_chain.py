"""Chained local reuse builds (v150-a, v150-b, v150-c, then v1.5.0): each extends the last."""

from __future__ import annotations

import os
import re

import pyarrow.parquet as pq
import pytest

from marinedata.gates.pool_config import PoolConfig
from marinedata.pool_export import build_pool_config
from marinedata.pool_export_reuse import PoolReuseError, load_previous, release_tag
from marinedata.pool_lock import pool_lock_problems
from marinedata.release_publish_extend import assert_extend, file_sha256
from marinedata.release_publish_pool import _refuse, plan_ops
from tests.test_pool_export import _make_pool

CFG = PoolConfig(audit_min_source_rows=1000)
STEPS = (("v1.4.0", 9), ("v150-a", 14), ("v150-b", 20), ("v150-c", 26), ("v1.5.0", 33))


def _chain(tmp_path):
    outs, prev = {}, None
    for rid, n in STEPS:
        pool = tmp_path / f"pool-{rid}"
        _make_pool(pool, n=n)  # same images for i < previous n: a strict superset
        out = tmp_path / rid
        res = build_pool_config(pool, out, CFG, release_id=rid, reuse_dir=prev)
        outs[rid], prev = (out, res), out
    return outs


def _names(folder):
    return sorted(p.name for p in (folder / "data" / "pretrain-pool").glob("*.parquet"))


def test_intermediate_release_ids_give_distinct_shard_tags() -> None:
    tags = [release_tag(r) for r, _ in STEPS]
    assert tags == ["v140", "v150a", "v150b", "v150c", "v150"] and len(set(tags)) == 5


def test_each_build_extends_the_previous_local_dir_and_locks_all_shards(tmp_path) -> None:
    outs = _chain(tmp_path)
    seen: set[str] = set()
    for rid, n in STEPS:
        out, res = outs[rid]
        shas = []
        for p in sorted((out / "data" / "pretrain-pool").glob("*.parquet")):
            shas += pq.read_table(p, columns=["image_sha256"]).column(0).to_pylist()
        assert len(shas) == len(set(shas)) == n == res.n_rows
        assert seen <= set(shas)  # an earlier tranche's rows are never dropped
        seen = set(shas)
        assert pool_lock_problems(out / "release.lock.yaml", out) == []
        assert len(load_previous(out).rows) == n


def test_shards_of_every_tranche_are_hardlinked_forward_and_named_by_tag(tmp_path) -> None:
    outs = _chain(tmp_path)
    final = outs["v1.5.0"][0]
    for rid, _n in STEPS[1:]:
        tag = release_tag(rid)
        mine = [n for n in _names(outs[rid][0]) if f"train-{tag}-" in n]
        assert mine and all(
            re.fullmatch(rf"train-{tag}-\d{{5}}-of-\d{{5}}\.parquet", n) for n in mine
        )
        for n in mine:
            a, b = outs[rid][0] / "data/pretrain-pool" / n, final / "data/pretrain-pool" / n
            assert os.stat(a).st_ino == os.stat(b).st_ino
    assert (
        len({re.match(r"train-(v\d+[a-z]*)-", n).group(1) for n in _names(final) if "-v" in n}) == 4
    )


def test_publish_plan_adds_several_new_shard_groups_and_keeps_the_released_ones(tmp_path) -> None:
    outs = _chain(tmp_path)
    base, final = outs["v1.4.0"][0], outs["v1.5.0"][0]
    old = {p.name: file_sha256(p) for p in (base / "data/pretrain-pool").glob("*.parquet")}
    hub_files = {f"data/pretrain-pool/{n}" for n in old} | {"README.md", "croissant.json"}
    hub_sha = {f"data/pretrain-pool/{n}": s for n, s in old.items()}
    (final / "GATES.json").write_text("{}")
    (final / "croissant.json").write_text("{}")
    ops = plan_ops(final, final, hub_files, "r", "{}", hub_sha)
    kinds = {o.path: o.kind for o in ops}
    assert all(kinds[f"data/pretrain-pool/{n}"] == "keep" for n in old)
    added = {k for k, v in kinds.items() if k.startswith("data/pretrain-pool/") and v == "add"}
    assert {re.match(r".*train-(v\d+[a-z]*)-", k).group(1) for k in added} == {
        "v150a",
        "v150b",
        "v150c",
        "v150",
    }
    assert_extend(ops, _refuse)  # the guard accepts several new groups


def test_a_chain_step_that_drops_an_earlier_tranche_row_is_refused(tmp_path) -> None:
    outs = _chain(tmp_path)
    small = tmp_path / "pool-small"
    _make_pool(small, n=30)  # fewer than the final's 33 rows
    with pytest.raises(PoolReuseError, match="not in the new selection"):
        build_pool_config(
            small, tmp_path / "x", CFG, release_id="v1.5.1", reuse_dir=outs["v1.5.0"][0]
        )


def test_croissant_and_card_totals_with_several_new_shard_groups() -> None:
    from marinedata.pool_croissant_extend import extend_croissant, extend_problems
    from tests.test_pool_card_extend import _obj, _pool, _root

    root = _root()
    pool = _pool(root)
    extra = [_obj(f"pretrain-pool/train-{t}-00000-of-00001.parquet", c * 64)
             for t, c in (("v150a", "4"), ("v150b", "5"), ("v150c", "6"))]  # fmt: skip
    pool = {**pool, "distribution": [*pool["distribution"], *extra]}
    out = extend_croissant(root, pool, "v1.5.0", "2026-11-25", 1)
    assert extend_problems(root, out) == []
    ids = [d["@id"] for d in out["distribution"]]
    assert all(f"train-{t}-" in " ".join(ids) for t in ("v140", "v150a", "v150b", "v150c"))
