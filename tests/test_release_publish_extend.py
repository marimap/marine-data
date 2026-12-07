"""Extend mode of the pool publish: new shards and a sources file are adds; old data is kept."""

from __future__ import annotations

import hashlib
import json
from types import SimpleNamespace

import pytest

from marinedata.release_publish_extend import (
    assert_extend,
    file_sha256,
    hub_data_sha256,
    is_extend,
)
from marinedata.release_publish_pool import Op, PoolPublishRefused, _refuse, plan_ops

OLD = "data/pretrain-pool/train-00000-of-00001.parquet"
NEW = "data/pretrain-pool/train-v140-00000-of-00001.parquet"


def _folder(tmp_path):
    d = tmp_path / "data" / "pretrain-pool"
    d.mkdir(parents=True)
    (d / "train-00000-of-00001.parquet").write_bytes(b"old shard")
    (d / "train-v140-00000-of-00001.parquet").write_bytes(b"new shard")
    s = tmp_path / "data" / "sources"
    s.mkdir(parents=True)
    (s / "sources-pool.parquet").write_bytes(b"sources")
    for name in ("GATES.json", "croissant.json", "ATTRIBUTION.parquet", "ATTRIBUTION.md"):
        (tmp_path / name).write_text("x")
    (tmp_path / "release.lock.yaml").write_text("sources: []\n")
    (tmp_path / "RELEASE.json").write_text(
        json.dumps({"release": "v1.4.0", "kind": "pool", "lock_sources": []})
    )
    return tmp_path


def _hub(tmp_path, old_bytes=b"old shard"):
    files = {OLD, "README.md", "croissant.json", "provenance/pretrain-pool/GATES.json"}
    return files, {OLD: hashlib.sha256(old_bytes).hexdigest()}


def test_is_extend_only_when_the_config_has_data_on_the_hub() -> None:
    assert is_extend([OLD, "README.md"])
    assert not is_extend(["README.md", "data/images/train-0.parquet"])


def test_extend_accepts_new_shards_sources_file_provenance_and_card_modifies(tmp_path) -> None:
    folder = _folder(tmp_path)
    files, sha = _hub(tmp_path)
    ops = plan_ops(folder, folder, files, "r", "{}", sha)
    kinds = {o.path: o.kind for o in ops}
    assert kinds[OLD] == "keep" and kinds[NEW] == "add"
    assert kinds["data/sources/sources-pool.parquet"] == "add"
    assert kinds["provenance/pretrain-pool/GATES.json"] == "modify"
    assert kinds["README.md"] == kinds["croissant.json"] == "modify"
    assert_extend(ops, _refuse)


def test_extend_refuses_a_name_collision_with_other_bytes(tmp_path) -> None:
    folder = _folder(tmp_path)
    files, sha = _hub(tmp_path, old_bytes=b"different")
    ops = plan_ops(folder, folder, files, "r", "{}", sha)
    assert {o.path: o.kind for o in ops}[OLD] == "modify"
    with pytest.raises(PoolPublishRefused, match="existing data file"):
        assert_extend(ops, _refuse)


def test_extend_refuses_a_data_file_without_a_hub_hash(tmp_path) -> None:
    folder = _folder(tmp_path)
    files, _ = _hub(tmp_path)
    ops = plan_ops(folder, folder, files, "r", "{}", {})
    with pytest.raises(PoolPublishRefused):
        assert_extend(ops, _refuse)


@pytest.mark.parametrize(
    "op",
    [
        Op(OLD, "delete", 0),
        Op("provenance/pretrain-pool/x.json", "delete", 0),
        Op("data/sources/sources-0.parquet", "modify", 1),
        Op("data/images/train-0.parquet", "add", 1),
        Op("provenance/images/x.json", "modify", 1),
        Op("README.md", "add", 1),
    ],
)
def test_extend_refuses_delete_other_modifies_and_stray_paths(op) -> None:
    with pytest.raises(PoolPublishRefused):
        assert_extend([op], _refuse)


def test_hub_data_sha256_reads_lfs_hashes_and_skips_files_without_one() -> None:
    infos = [
        SimpleNamespace(path="a", lfs=SimpleNamespace(sha256="h1")),
        SimpleNamespace(path="b", lfs=None),
    ]

    def get_paths_info(repo_id, paths, *, repo_type, revision):  # HfApi's signature
        assert isinstance(repo_id, str) and paths == ["a", "b"] and revision == "sha"
        return infos

    api = SimpleNamespace(get_paths_info=get_paths_info)
    assert hub_data_sha256(api, "r/m", "sha", ["a", "b"]) == {"a": "h1"}


def test_file_sha256(tmp_path) -> None:
    p = tmp_path / "f"
    p.write_bytes(b"abc")
    assert file_sha256(p) == hashlib.sha256(b"abc").hexdigest()
