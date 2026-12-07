"""Pool release publish: gate union, additive card merge, additive-only guard, pool lock."""

from __future__ import annotations

import json

import pytest
import yaml

from marinedata.gates import REQUIRED, publish_verdict
from marinedata.pool_card_merge import CardMergeError, merge_card, pool_blocks, version_row
from marinedata.pool_lock import pool_lock_problems, write_pool_lock
from marinedata.release_publish_pool import (
    Op,
    PoolPublishRefused,
    assert_additive,
    is_pool_release,
    plan_ops,
    public_release,
    render_tsv,
)

HUB = """---
pretty_name: Hub
configs:
- config_name: images
  data_files:
  - split: train
    path: data/images/train-*.parquet
dataset_info:
- config_name: images
  features:
  - name: a
    dtype: string
---

# Hub

## Takedown

text

## Versions and changelog

intro

| Version | Date | Notes |
|---|---|---|
| v1.0 | 2026-10-07 | first |
| v1.2.0 | 2026-11-01 | latest |

**v1.2.0**

- notes
"""
POOL = """---
pretty_name: pool
configs:
- config_name: pretrain-pool
  data_files:
  - split: train
    path: data/pretrain-pool/train-*.parquet
dataset_info:
- config_name: pretrain-pool
  download_size: 5
  splits:
  - name: train
    num_examples: 3
---

# pool
"""
SECTION = "## Attribution (pretrain-pool)\n\ntable\n\n## Curation and QC (pretrain-pool)\n\nqc\n"
ROW = version_row("v1.3.0", "2026-11-16", 3, 2)


def _verbatim_outside(merged: str, original: str, inserted: list[str]) -> bool:
    rest = merged
    for block in inserted:
        assert block in rest
        rest = rest.replace(block, "", 1)
    return rest == original


def test_merge_keeps_hub_readme_byte_identical_outside_inserted_blocks() -> None:
    merged = merge_card(HUB, POOL, SECTION, ROW)
    configs, info = pool_blocks(POOL)
    inserted = [
        "\n".join(configs) + "\n",
        "\n".join(info) + "\n",
        SECTION + "\n",
        ROW + "\n",
    ]
    assert _verbatim_outside(merged, HUB, inserted)
    assert merged.index("- config_name: pretrain-pool") < merged.index("dataset_info:")
    assert merged.index("Attribution (pretrain-pool)") < merged.index("## Versions and changelog")
    assert merged.index("| v1.2.0 |") < merged.index("| v1.3.0 |") < merged.index("**v1.2.0**")


@pytest.mark.parametrize(
    "mutate",
    [
        lambda h: h.replace("## Versions and changelog", "## History"),
        lambda h: h.replace("dataset_info:", "dataset_infos:"),
        lambda h: h.replace("| Version |", "| Ver |"),
        lambda h: h.replace("\n---\n\n# Hub", "\nlicense: x\n---\n\n# Hub"),
        lambda h: h + "\n## Versions and changelog\n",
    ],
)
def test_merge_refuses_a_readme_it_cannot_extend_exactly(mutate) -> None:
    with pytest.raises(CardMergeError):
        merge_card(mutate(HUB), POOL, SECTION, ROW)


def test_merge_refuses_a_second_pool_config() -> None:
    once = merge_card(HUB, POOL, SECTION, ROW)
    with pytest.raises(CardMergeError, match="already"):
        merge_card(once, POOL, SECTION, ROW)


def _op(path: str, kind: str) -> Op:
    return Op(path, kind, 1)


def test_additive_guard_accepts_pool_adds_and_the_readme_modify() -> None:
    assert_additive(
        [
            _op("data/pretrain-pool/train-00000-of-00001.parquet", "add"),
            _op("provenance/pretrain-pool/GATES.json", "add"),
            _op("README.md", "modify"),
            _op("croissant.json", "modify"),
        ]
    )


@pytest.mark.parametrize(
    "op",
    [
        _op("data/images/train-00000.parquet", "delete"),
        _op("data/pretrain-pool/train-00000.parquet", "delete"),
        _op("croissant.json", "add"),
        _op("croissant.json", "delete"),
        _op("provenance/GATES.json", "modify"),
        _op("data/pretrain-pool/train-00000.parquet", "modify"),
        _op("docs/new.md", "add"),
        _op("README.md", "add"),
        _op("README.md", "delete"),
    ],
)
def test_additive_guard_refuses_delete_modify_and_adds_elsewhere(op: Op) -> None:
    with pytest.raises(PoolPublishRefused, match="not additive"):
        assert_additive([_op("README.md", "modify"), op])


def _gates(summary: list[str] | None, names: list[str]) -> dict:
    g = {n: {"passed": True} for n in names}
    if summary is not None:
        g["summary"] = {"required_for_publish": summary}
    return g


def test_publish_gates_are_the_union_of_defaults_and_the_summary(tmp_path) -> None:
    seven = [*REQUIRED, "pool"]
    (tmp_path / "GATES.json").write_text(json.dumps(_gates(seven, seven)))
    required, problems = publish_verdict(tmp_path)
    assert {"privacy", "croissant", "pool", *REQUIRED} <= set(required)
    assert sorted(problems) == ["gate croissant: missing", "gate privacy: missing"]
    # a summary that lists fewer gates never removes a default one
    (tmp_path / "GATES.json").write_text(json.dumps(_gates(["licence"], seven)))
    assert {"dedup", "privacy", "croissant"} <= set(publish_verdict(tmp_path)[0])
    (tmp_path / "GATES.json").write_text(
        json.dumps(_gates(seven, [*seven, "privacy", "croissant"]))
    )
    assert publish_verdict(tmp_path)[1] == []


def _release(tmp_path):
    shards = []
    for i in range(2):
        p = tmp_path / "data" / "pretrain-pool" / f"train-0000{i}-of-00002.parquet"
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(f"shard{i}".encode())
        shards.append(p)
    plan, pool = tmp_path / "plan.yaml", tmp_path / "pool.parquet"
    plan.write_text("name: p\n")
    pool.write_bytes(b"pool")
    src = [{"id": "s1", "licence_id": "CC0-1.0", "licence_tier": "T1_PERMISSIVE", "n_images": 3}]
    lock = write_pool_lock(
        tmp_path, release_id="v1.3.0", flavour="open", config="pretrain-pool",
        plan_file=plan, pool_parquet=pool, shards=shards, sources=src,
    )  # fmt: skip
    return shards, lock


def test_pool_lock_pins_plan_pool_shards_and_sources(tmp_path) -> None:
    shards, lock = _release(tmp_path)
    doc = yaml.safe_load(lock.read_text())
    assert doc["kind"] == "pool" and doc["release_id"] == "v1.3.0"
    assert set(doc["shards"]) == {p.name for p in shards}
    assert doc["sources"][0]["licence_id"] == "CC0-1.0"
    assert len(doc["plan_sha256"]) == len(doc["pool_parquet_sha256"]) == 64
    assert pool_lock_problems(lock, tmp_path) == []
    shards[0].write_bytes(b"changed")
    assert "does not hash" in pool_lock_problems(lock, tmp_path)[0]


def test_pool_lock_refuses_a_missing_plan(tmp_path) -> None:
    with pytest.raises(FileNotFoundError, match="pool plan"):
        write_pool_lock(
            tmp_path, release_id="v", flavour="open", config="pretrain-pool",
            plan_file=tmp_path / "nope.yaml", pool_parquet=tmp_path / "x", shards=[], sources=[],
        )  # fmt: skip


def test_plan_ops_classifies_against_the_hub_and_the_guard_passes(tmp_path) -> None:
    shards, _ = _release(tmp_path)
    for name in ("GATES.json", "croissant.json", "ATTRIBUTION.parquet", "ATTRIBUTION.md"):
        (tmp_path / name).write_text("x")
    release = {
        "release": "v1.3.0", "kind": "pool", "flavour": "open", "repo_id": "r/m",
        "lock_sha256": "a" * 64, "configs": {"pretrain-pool": {"train": 3}},
        "lock_sources": [{"id": "s1", "evidence": "/Users/x/private"}],
    }  # fmt: skip
    (tmp_path / "RELEASE.json").write_text(json.dumps(release))
    ops = plan_ops(tmp_path, tmp_path, {"README.md", "croissant.json"}, "new readme")
    kinds = {o.path: o.kind for o in ops}
    assert kinds["README.md"] == "modify"
    assert [k for p, k in kinds.items() if k == "modify"] == ["modify"]
    assert "provenance/pretrain-pool/croissant.json" in kinds
    assert "croissant.json" not in kinds  # no root croissant given: it is not touched
    assert_additive(ops)
    with_root = plan_ops(tmp_path, tmp_path, {"README.md", "croissant.json"}, "r", "{}")
    assert {o.path: o.kind for o in with_root}["croissant.json"] == "modify"
    assert_additive(with_root)
    assert "\tmodify\t" in render_tsv(ops)
    # a clash with an existing pool path is a modify, which the guard refuses
    clash = plan_ops(tmp_path, tmp_path, {f"data/pretrain-pool/{shards[0].name}"}, "r")
    with pytest.raises(PoolPublishRefused):
        assert_additive(clash)


def test_public_release_drops_evidence_and_paths() -> None:
    lock = {"sources": [{"id": "s1", "licence_id": "CC0-1.0"}]}
    out = public_release(
        {"release": "v1", "kind": "pool", "lock_sources": [{"evidence": "x"}]}, lock
    )
    assert out == {"release": "v1", "kind": "pool", "sources": lock["sources"]}


def test_is_pool_release(tmp_path) -> None:
    assert not is_pool_release(tmp_path)
    (tmp_path / "RELEASE.json").write_text('{"kind": "pool"}')
    assert is_pool_release(tmp_path)
