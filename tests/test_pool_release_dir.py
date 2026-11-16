"""pretrain-pool release dir: RELEASE.json, README.md, flavour, and the masks gate's
declared-unlabelled rule. Offline."""

from __future__ import annotations

import json
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from marinedata.curate.pool_plan import load_plan
from marinedata.gates.masks import run_masks_gate
from marinedata.pool_export import build_pool_config
from marinedata.pool_release import PoolReleaseError, derive_flavour
from tests.test_pool_export import _make_pool

DECLARED = {"pretrain-pool": {"labels": "none", "declared_by": "pool plan t"}}


def _build(tmp_path: Path, plan: str | None = "labels: none\n", **override) -> Path:
    pool = tmp_path / "pool"
    _make_pool(pool, 20, **override)
    if plan is not None:
        (pool / "plan.yaml").write_text(plan)
    out = tmp_path / "out"
    build_pool_config(pool, out, release_id="t")
    return out


def test_release_json_and_readme_written(tmp_path):
    out = _build(tmp_path)
    release = json.loads((out / "RELEASE.json").read_text())
    assert release["flavour"] == "open"
    assert release["configs"] == {"pretrain-pool": {"train": 20}}
    assert release["unlabelled_configs"]["pretrain-pool"]["labels"] == "none"
    sources = {s["id"]: s for s in release["lock_sources"]}
    assert sorted(sources) == ["a", "b", "c"]
    for s in sources.values():
        assert s["licence_tier"] == "T1_PERMISSIVE" and s["tdm_signal"] == "none"
        assert s["access_class"] == "open" and s["licence_id"] == "CC-BY-4.0"
    text = (out / "README.md").read_text()
    assert text.startswith("---\n") and "config_name: pretrain-pool" in text
    assert "data/pretrain-pool/train-*.parquet" in text and "## Attribution (pretrain-pool)" in text


def test_undeclared_plan_has_no_unlabelled_entry(tmp_path):
    out = _build(tmp_path, plan="name: p\n")
    assert "unlabelled_configs" not in json.loads((out / "RELEASE.json").read_text())


def test_nc_licence_blocks_with_per_source_licences():
    with pytest.raises(PoolReleaseError, match=r"b: CC-BY-NC-4\.0"):
        derive_flavour({"a": "CC-BY-4.0", "b": "CC-BY-NC-4.0"})
    assert derive_flavour({"a": "CC0-1.0", "b": "CC-BY-3.0"}) == "open"


def test_plan_labels_only_none(tmp_path):
    p = tmp_path / "p.yaml"
    p.write_text("labels: some\n")
    with pytest.raises(ValueError, match="labels"):
        load_plan(p)


def test_masks_declared_unlabelled_without_masks_is_not_applicable(tmp_path):
    out = _build(tmp_path)
    result = run_masks_gate(out)
    assert result.passed and result.not_applicable and "labels: none" in result.not_applicable
    assert result.to_dict()["not_applicable"] == result.not_applicable


def test_masks_undeclared_without_masks_still_fails(tmp_path):
    out = _build(tmp_path, plan="name: p\n")
    result = run_masks_gate(out)
    assert not result.passed and result.not_applicable is None
    assert any("no mask rows found" in f for f in result.failures)


def test_masks_declared_but_mask_rows_present_fails(tmp_path):
    out = _build(tmp_path)
    shard = out / "data" / "pretrain-pool" / "contradiction.parquet"
    pq.write_table(
        pa.table(
            {
                "image": [{"bytes": b"x", "path": "a"}],
                "mask": [{"bytes": b"x", "path": "m"}],
                "class_map": [[{"id": 1}]],
            }
        ),
        shard,
    )
    result = run_masks_gate(out)
    assert not result.passed and result.not_applicable is None
    assert any("unlabelled_has_masks" in f for f in result.failures)
