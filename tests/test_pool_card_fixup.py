from __future__ import annotations

import copy
import hashlib
import json

import pytest

from marinedata.pool_card_fixup import (
    config_count,
    croissant_is_additive,
    merge_croissant,
    update_card_version,
)
from marinedata.pool_card_merge import CardMergeError

CARD = """---
configs:
- config_name: a
  data_files: x
- config_name: b
  data_files: y
- config_name: pretrain-pool
  data_files: z
dataset_info:
- config_name: a
- config_name: b
- config_name: pretrain-pool
---

The data ships as 2 streamable Parquet configurations. More.
The current release is v1.2.0 (published 2026-11-01); history.

| Configurations | 2 (listed under [Supported tasks](#supported-tasks)) |
| Current version | v1.2.0, built 2026-10-30, published 2026-11-01 |
"""


def _digest(shards: list[dict]) -> str:
    lines = sorted(f"{s['sha256']}  {s['@id']}" for s in shards)
    return hashlib.sha256("\n".join(lines).encode()).hexdigest()


def _obj(path: str, sha: str) -> dict:
    return {"@type": "cr:FileObject", "@id": path, "name": path, "sha256": sha}


def _root() -> dict:
    shards = [_obj("a/train-0.parquet", "1" * 64)]
    repo = {"@type": "cr:FileObject", "@id": "repo", "sha256": _digest(shards)}
    return {
        "name": "m", "version": "1.2.0", "license": ["MIT"],
        "distribution": [repo, *shards],
        "recordSet": [{"@type": "cr:RecordSet", "@id": "a"}],
    }  # fmt: skip


def _pool() -> dict:
    return {
        "license": ["MIT", "CC0"],
        "distribution": [
            {"@type": "cr:FileObject", "@id": "repo", "sha256": "0" * 64},
            _obj("pretrain-pool/train-0.parquet", "2" * 64),
            {"@type": "cr:FileSet", "@id": "pretrain-pool-parquet"},
        ],
        "recordSet": [{"@type": "cr:RecordSet", "@id": "pretrain-pool"}],
    }


def test_config_count_counts_the_configs_list_not_dataset_info() -> None:
    assert config_count(CARD) == 3


def test_update_card_version_changes_only_the_version_and_count_statements() -> None:
    out = update_card_version(CARD, "v1.3.0", "2026-11-16")
    changed = [(a, b) for a, b in zip(CARD.split("\n"), out.split("\n"), strict=True) if a != b]
    assert len(changed) == 4  # intro, release (own line here), count row, version row
    assert "ships as 3 streamable" in out
    assert "current release is v1.3.0 (published 2026-11-16);" in out
    assert "| Configurations | 3 (" in out
    assert "| Current version | v1.3.0, published 2026-11-16 |" in out


@pytest.mark.parametrize(
    "bad",
    [
        lambda c: c.replace("The data ships as 2 streamable", "The data ships as many"),
        lambda c: c + "\n| Current version | v1.2.0, built 2026-10-30, published 2026-11-01 |",
        lambda c: c.replace("| Configurations | 2 (", "| Configs | 2 ("),
    ],
)
def test_update_card_version_refuses_a_missing_or_ambiguous_anchor(bad) -> None:
    with pytest.raises(CardMergeError):
        update_card_version(bad(CARD), "v1.3.0", "2026-11-16")


def test_merge_croissant_only_adds_and_recomputes_the_repo_digest() -> None:
    root, pool = _root(), _pool()
    before = copy.deepcopy(root)
    merged = merge_croissant(root, pool)
    assert root == before  # immutable
    assert croissant_is_additive(root, merged) == []
    assert [r["@id"] for r in merged["recordSet"]] == ["a", "pretrain-pool"]
    ids = [d["@id"] for d in merged["distribution"]]
    assert ids == [
        "repo",
        "a/train-0.parquet",
        "pretrain-pool/train-0.parquet",
        "pretrain-pool-parquet",
    ]
    shards = [
        d for d in merged["distribution"] if d["@type"] == "cr:FileObject" and d["@id"] != "repo"
    ]
    assert merged["distribution"][0]["sha256"] == _digest(shards)
    assert merged["license"] == ["MIT", "CC0"]
    assert merged["version"] == "1.2.0"


def test_merge_croissant_refuses_a_second_pool_and_a_stale_root_digest() -> None:
    merged = merge_croissant(_root(), _pool())
    with pytest.raises(CardMergeError, match="already has"):
        merge_croissant(merged, _pool())
    stale = _root()
    stale["distribution"][0]["sha256"] = "f" * 64
    with pytest.raises(CardMergeError, match="digest"):
        merge_croissant(stale, _pool())


def test_croissant_is_additive_flags_removed_and_changed_entries() -> None:
    root = _root()
    merged = merge_croissant(root, _pool())
    gone = json.loads(json.dumps(merged))
    gone["recordSet"] = gone["recordSet"][1:]
    gone["name"] = "other"
    problems = croissant_is_additive(root, gone)
    assert any("name" in p for p in problems) and any("'a'" in p for p in problems)
