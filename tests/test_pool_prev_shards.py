"""Shard-less previous release: stubs + Hub pins replace the old shard files (no network)."""

from __future__ import annotations

import json
import shutil

import pytest
import yaml

from marinedata.gates.pool_config import PoolConfig
from marinedata.gates.runner import GateOptions, run_gate
from marinedata.pool_export import build_pool_config
from marinedata.pool_export_reuse import PoolReuseError
from marinedata.pool_lock import pool_lock_problems
from marinedata.pool_prev_shards import (
    PrevShardsError,
    entries,
    write_stubs,
)
from marinedata.release_publish_extend import file_sha256
from marinedata.release_publish_pool import PROVENANCE_FILES, plan_ops, render_tsv
from tests.test_pool_export import _make_pool

CFG = PoolConfig(audit_min_source_rows=1000)
OLD_N, NEW_N = 12, 20
REPO = "owner/repo"


class _Hub:
    """Stands in for the Hub: ``{(repo, tag, config, name): sha}``; records the checks."""

    def __init__(self, shas: dict[str, str]) -> None:
        self.shas, self.calls = dict(shas), 0

    def __call__(self, repo, tag, config, pinned) -> None:
        self.calls += 1
        bad = [n for n, s in pinned.items() if self.shas.get(n) != s]
        if bad:
            raise PrevShardsError(f"hub mismatch {bad[0]}")


def _lock_shards(folder) -> dict[str, str]:
    return yaml.safe_load((folder / "release.lock.yaml").read_text())["shards"]


def _setup(tmp_path):
    """v1.3.0 with files (A) and the same release as stubs only (B); both extended to v1.4.0."""
    pool1, pool2 = tmp_path / "pool1", tmp_path / "pool2"
    _make_pool(pool1, n=OLD_N)
    _make_pool(pool2, n=NEW_N)
    a = tmp_path / "v130"
    build_pool_config(pool1, a, CFG, release_id="v1.3.0")
    run_gate("dedup", a, GateOptions())  # writes phash.parquet, as every published release has
    b = tmp_path / "v130-stub"
    shutil.copytree(a, b)
    hub = _Hub(_lock_shards(a))
    write_stubs(b, "pretrain-pool", REPO, "v1.3.0", _lock_shards(b), hub)
    for p in (b / "data" / "pretrain-pool").glob("*.parquet"):
        p.unlink()
    return pool2, a, b, hub


def test_stub_build_equals_with_files_build(tmp_path) -> None:
    pool2, a, b, hub = _setup(tmp_path)
    out_a, out_b = tmp_path / "v140-a", tmp_path / "v140-b"
    ra = build_pool_config(pool2, out_a, CFG, release_id="v1.4.0", reuse_dir=a)
    rb = build_pool_config(pool2, out_b, CFG, release_id="v1.4.0", reuse_dir=b, hub_verify=hub)
    assert ra.n_rows == rb.n_rows == NEW_N
    assert (out_a / "release.lock.yaml").read_bytes() == (out_b / "release.lock.yaml").read_bytes()
    assert (out_a / "ATTRIBUTION.parquet").read_bytes() == (
        out_b / "ATTRIBUTION.parquet"
    ).read_bytes()
    new_a = {p.name for p in ra.shards} - set(_lock_shards(a))
    assert {p.name for p in rb.shards} == new_a  # the new build dir holds only the new shards
    assert pool_lock_problems(out_b / "release.lock.yaml", out_b) == []
    assert set(entries(out_b)) == set(_lock_shards(a))
    assert hub.calls >= 2


def test_gates_and_ops_match_the_with_files_case(tmp_path, monkeypatch) -> None:
    streamed = []
    monkeypatch.setattr(
        "marinedata.pool_prev_shards.stream_one_row", lambda *a: streamed.append(a) or {}
    )
    pool2, a, b, hub = _setup(tmp_path)
    out_a, out_b = tmp_path / "v140-a", tmp_path / "v140-b"
    build_pool_config(pool2, out_a, CFG, release_id="v1.4.0", reuse_dir=a)
    build_pool_config(pool2, out_b, CFG, release_id="v1.4.0", reuse_dir=b, hub_verify=hub)
    for name in ("licence", "dedup", "splits", "card", "croissant", "load"):
        ga = run_gate(name, out_a, GateOptions())
        gb = run_gate(name, out_b, GateOptions())
        assert ga.passed == gb.passed, name
        if name != "dedup":  # dedup text differs: a stub pair is not re-fingerprinted from bytes
            assert ga.failures == gb.failures, name
    assert streamed == [(REPO, "v1.3.0", "pretrain-pool", min(_lock_shards(a)))]
    hub_sha = {f"data/pretrain-pool/{n}": s for n, s in _lock_shards(a).items()}
    hub_files = set(hub_sha)
    for out in (out_a, out_b):
        for extra in PROVENANCE_FILES:
            if not (out / extra).exists():
                (out / extra).write_text("{}")
    ops_a = plan_ops(out_a, out_a, hub_files, "readme", None, hub_sha)
    ops_b = plan_ops(out_b, out_b, hub_files, "readme", None, hub_sha)
    assert render_tsv(ops_a) == render_tsv(ops_b)
    assert sum(o.kind == "keep" for o in ops_b) == len(hub_sha)


def test_tampered_hub_sha_is_refused(tmp_path) -> None:
    pool2, _a, b, hub = _setup(tmp_path)
    name = next(iter(hub.shas))
    bad = _Hub({**hub.shas, name: "0" * 64})
    with pytest.raises(PoolReuseError, match="hub mismatch"):
        build_pool_config(
            pool2, tmp_path / "v140", CFG, release_id="v1.4.0", reuse_dir=b, hub_verify=bad
        )


def test_tampered_stub_or_pin_is_refused(tmp_path) -> None:
    pool2, _a, b, hub = _setup(tmp_path)
    stub = next((b / "meta" / "pretrain-pool").glob("*.parquet"))
    stub.write_bytes(stub.read_bytes() + b"x")
    with pytest.raises(PoolReuseError, match="does not hash"):
        build_pool_config(
            pool2, tmp_path / "v140", CFG, release_id="v1.4.0", reuse_dir=b, hub_verify=hub
        )
    manifest = json.loads((b / "PREV_SHARDS.json").read_text())
    manifest["shards"][stub.name]["sha256"] = "1" * 64
    (b / "PREV_SHARDS.json").write_text(json.dumps(manifest))
    with pytest.raises(PoolReuseError, match="do not hash to the previous lock"):
        build_pool_config(
            pool2, tmp_path / "v141", CFG, release_id="v1.4.0", reuse_dir=b, hub_verify=hub
        )


def test_missing_shard_without_a_pin_is_refused(tmp_path) -> None:
    pool2, a, _b, _hub = _setup(tmp_path)
    next((a / "data" / "pretrain-pool").glob("*.parquet")).unlink()
    with pytest.raises(PoolReuseError, match="differing"):
        build_pool_config(pool2, tmp_path / "v140", CFG, release_id="v1.4.0", reuse_dir=a)


def test_write_stubs_refuses_a_sha_the_hub_does_not_have(tmp_path) -> None:
    pool1 = tmp_path / "pool1"
    _make_pool(pool1, n=OLD_N)
    out = tmp_path / "v130"
    build_pool_config(pool1, out, CFG, release_id="v1.3.0")
    lock = _lock_shards(out)
    with pytest.raises(PrevShardsError):
        write_stubs(out, "pretrain-pool", REPO, "v1.3.0", lock, _Hub({}))
    assert not (out / "PREV_SHARDS.json").exists()
    assert file_sha256(next((out / "data" / "pretrain-pool").glob("*.parquet")))
