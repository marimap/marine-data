"""Extend-mode card and croissant refresh: only the touched blocks change."""

from __future__ import annotations

import copy
import difflib
import hashlib
import json

import pytest

from marinedata.pool_card_extend import add_cite_entries, add_sources_file, extend_card
from marinedata.pool_card_merge import CardMergeError
from marinedata.pool_croissant_extend import extend_croissant, extend_problems

POOL_README = """---
configs:
- config_name: pretrain-pool
  data_files:
  - split: train
    path: data/pretrain-pool/train-*.parquet
dataset_info:
- config_name: pretrain-pool
  download_size: 300
  splits:
  - name: train
    num_bytes: 300
    num_examples: 30
---
body
"""

SECTION = """## Attribution (pretrain-pool)

| Source | Record | Creator | Licence | Images |
|---|---|---|---|---:|
| amy-pool | [z](https://z) | B | [CC-BY-4.0](https://cc/by4) | 20 |
| imos-pool | [i](https://i) | I | [CC-BY-4.0](https://cc/by4) | 10 |

| Region | Images |
|---|---:|
| WIO | 30 |

## Curation and QC (pretrain-pool)

qc text
"""

HUB = """---
license: other
configs:
- config_name: images
  data_files:
  - split: train
    path: data/images/train-*.parquet
- config_name: pretrain-pool
  data_files:
  - split: train
    path: data/pretrain-pool/train-*.parquet
- config_name: sources
  data_files:
  - split: train
    path: data/sources/train-*.parquet
dataset_info:
- config_name: images
  splits:
  - name: train
    num_examples: 5
- config_name: pretrain-pool
  download_size: 200
  splits:
  - name: train
    num_examples: 20
- config_name: sources
  splits:
  - name: train
    num_examples: 15
---

The data ships as 3 streamable Parquet configurations. Intro; every row carries the image_sha256 and the licence and attribution of its source. The `pretrain-pool` config adds 20 unlabelled images from 1 further sources.
The current release is v1.3.0 (published 2026-11-16); history.

| Field | Value |
|---|---|
| Configurations | 3 (listed under [Supported tasks](#supported-tasks)) |
| Images | 100 (train 80) |
| Unlabelled pool | 20 images (`pretrain-pool`, 1 sources, T0/T1 licences only) |
| Sources | 2, all permitting commercial use (MIT, CC BY 4.0) |
| Current version | v1.3.0, built 2026-11-15, published 2026-11-16 |

| `pretrain-pool` | Unlabelled pretraining | 20 (train 20) | `amy-pool` | One row per image. |
| `coral-masks` | Frozen prior-release config (v1.0) | 5 | `a` | n |

## Licensing

| Source | Image licence | Annotation licence | Attribution | Class |
|---|---|---|---|---|
| `a` | MIT | MIT | A (MIT) | open |
| `amy-pool` | CC BY 4.0 | none | A | open |

Credits: x.

## Attribution (pretrain-pool)

old table

## Curation and QC (pretrain-pool)

old qc

## Versions and changelog

| Version | Date | Notes |
|---|---|---|
| v1.3.0 | 2026-11-16 | old |

**v1.3.0**

- old block

## Citation

```bibtex
  version = {1.3.0},
```

Please also cite the sources you use:

- `a`: A cite

Footer.
"""  # noqa: E501


def _card(**kw):
    args = dict(
        hub=HUB, pool_readme=POOL_README, section=SECTION, tag="v1.4.0", date="2026-11-20",
        rows=30, gates=["dedup", "licence"],
        citations={"amy-pool": "Amy 2025", "imos-pool": "IMOS"},
        ack={"imos-pool": "IMOS AUV"},
        sources_file="data/sources/train-v140-00000-of-00001.parquet",
        sources_rows=5,
    )  # fmt: skip
    return extend_card(**{**args, **kw})


def test_card_changes_only_the_touched_blocks() -> None:
    out = _card()
    removed = [
        ln[1:]
        for ln in difflib.unified_diff(HUB.split("\n"), out.split("\n"), lineterm="", n=0)
        if ln.startswith("-") and not ln.startswith("---")
    ]
    # exactly these old lines go (the sources entry is only re-aligned by the diff)
    assert set(removed) == {
        "  download_size: 200", "- config_name: sources", "  splits:", "  - name: train",
        "    num_examples: 15", HUB.split("\n")[HUB.split("\n").index("") + 1],
        "The current release is v1.3.0 (published 2026-11-16); history.",
        "| Unlabelled pool | 20 images (`pretrain-pool`, 1 sources, T0/T1 licences only) |",
        "| Sources | 2, all permitting commercial use (MIT, CC BY 4.0) |",
        "| Current version | v1.3.0, built 2026-11-15, published 2026-11-16 |",
        "| `pretrain-pool` | Unlabelled pretraining | 20 (train 20) | `amy-pool` | One row per image. |",  # noqa: E501
        "old table", "old qc", "  version = {1.3.0},",
    }  # fmt: skip
    assert "| Sources | 3, all permitting" in out
    assert "| Unlabelled pool | 30 images (`pretrain-pool`, 2 sources" in out
    assert "num_examples: 30" in out and "num_examples: 15" not in out
    assert "num_bytes: 300" in out and "download_size: 300" in out
    assert "| `imos-pool` | [CC BY 4.0]" in out  # licensing row for the new source only
    assert out.count("| `amy-pool` | CC BY 4.0 | none") == 1
    assert "| `pretrain-pool` | Unlabelled pretraining | 30 (train 30) |" in out
    assert "**v1.4.0**" in out and "- **Added:** 10 images" in out
    assert "| v1.4.0 | 2026-11-20 | Additive:" in out and "| v1.3.0 | 2026-11-16 | old |" in out
    assert (
        "The current release is v1.4.0 (published 2026-11-20)" in out and "version = {1.4.0}" in out
    )
    assert "### Acknowledgements (pretrain-pool)" in out and "- `imos-pool`: IMOS AUV" in out
    assert "- `a`: A cite\n- `amy-pool`: Amy 2025\n- `imos-pool`: IMOS\n" in out
    assert "old table" not in out and "old qc" not in out and "qc text" in out
    assert "path: [" not in out  # the sources glob already matches the new file
    assert "- config_name: sources\n  splits:\n  - name: train\n    num_examples: 20" in out
    assert out.endswith("Footer.\n")


def test_card_refuses_a_foreign_section_inside_the_pool_block() -> None:
    bad = HUB.replace("old qc\n", "old qc\n\n## Something else\n\nx\n")
    with pytest.raises(CardMergeError, match="unexpected section"):
        _card(hub=bad)


def test_literal_sources_path_gets_the_new_file() -> None:
    hub = HUB.replace("data/sources/train-*.parquet", "data/sources/train-00000-of-00001.parquet")
    out = add_sources_file(hub, "data/sources/new.parquet", 5)
    assert "path: [data/sources/train-00000-of-00001.parquet, data/sources/new.parquet]" in out


def test_cite_entries_are_not_duplicated() -> None:
    once = add_cite_entries(HUB, {"a": "A cite", "z": "Z"})
    assert once.count("- `a`:") == 1 and "- `z`: Z\n" in once


def _digest(shards: list[dict]) -> str:
    return hashlib.sha256(
        "\n".join(sorted(f"{s['sha256']}  {s['@id']}" for s in shards)).encode()
    ).hexdigest()


def _obj(i: str, sha: str) -> dict:
    return {"@type": "cr:FileObject", "@id": i, "name": i, "sha256": sha}


def _root() -> dict:
    shards = [_obj("pretrain-pool/train-00000-of-00001.parquet", "1" * 64), _obj("img/a", "2" * 64)]
    repo = {"@type": "cr:FileObject", "@id": "repo", "sha256": _digest(shards)}
    return {
        "name": "x", "version": "1.3.0", "datePublished": "2026-11-16",
        "description": "v1.3.0: 12 configurations built from 20 source(s)",
        "citeAs": "version = {1.3.0}", "license": ["l1"],
        "distribution": [repo, *shards],
        "recordSet": [
            {"@id": "images", "name": "images"},
            {"@id": "pretrain-pool", "name": "pretrain-pool", "description": "20 rows"},
        ],
    }  # fmt: skip


def _pool(root: dict) -> dict:
    d = [x for x in root["distribution"] if x["@id"].startswith("pretrain-pool/")]
    d.append(_obj("pretrain-pool/train-v140-00000-of-00001.parquet", "3" * 64))
    return {
        "distribution": [{"@id": "repo"}, *d], "license": ["l1", "l2"],
        "recordSet": [{"@id": "pretrain-pool", "name": "pretrain-pool", "description": "30 rows"}],
    }  # fmt: skip


def test_croissant_diff_is_the_pool_record_version_and_date_only() -> None:
    root = _root()
    out = extend_croissant(root, _pool(root), "v1.4.0", "2026-11-20", 1)
    assert extend_problems(root, out) == []
    changed = {k for k in out if out[k] != root[k]}
    assert changed == {
        "version", "datePublished", "description", "citeAs", "license", "distribution", "recordSet",
    }  # fmt: skip
    assert out["version"] == "1.4.0" and out["datePublished"] == "2026-11-20"
    assert out["description"] == "v1.4.0: 12 configurations built from 21 source(s)"
    assert out["recordSet"][0] == root["recordSet"][0]
    assert out["recordSet"][1]["description"] == "30 rows"
    assert [d["@id"] for d in out["distribution"][1:3]] == [
        d["@id"] for d in root["distribution"][1:3]
    ]
    assert out["distribution"][-1]["@id"].endswith("train-v140-00000-of-00001.parquet")
    assert out["distribution"][0]["sha256"] == _digest(out["distribution"][1:])
    assert root == _root()  # input untouched


def test_croissant_refuses_a_changed_old_shard_and_a_touched_other_record() -> None:
    root = _root()
    pool = _pool(root)
    pool["distribution"][1] = _obj("pretrain-pool/train-00000-of-00001.parquet", "9" * 64)
    with pytest.raises(CardMergeError, match="differs"):
        extend_croissant(root, pool, "v1.4.0", "2026-11-20", 1)
    out = extend_croissant(root, _pool(root), "v1.4.0", "2026-11-20", 1)
    bad = copy.deepcopy(out)
    bad["recordSet"][0]["name"] = "changed"
    assert extend_problems(root, bad)


def test_extend_readme_and_croissant_text_from_a_release_folder(tmp_path) -> None:
    from marinedata.release_publish_pool_extend import extend_croissant_text, extend_readme

    (tmp_path / "data" / "sources").mkdir(parents=True)
    import pyarrow as pa
    import pyarrow.parquet as pq

    pq.write_table(
        pa.table({"source_id": ["a"] * 5}),
        tmp_path / "data/sources/train-v140-00000-of-00001.parquet",
    )
    (tmp_path / "CARD_SECTION.md").write_text(SECTION)
    (tmp_path / "README.md").write_text(POOL_README)
    (tmp_path / "RELEASE.json").write_text(
        json.dumps({"configs": {"pretrain-pool": {"train": 30}}})
    )
    root = _root()
    (tmp_path / "croissant.json").write_text(json.dumps(_pool(root)))

    class Reg:
        def source(self, sid):
            class S:
                citation = {"imos-pool": "IMOS cite"}.get(sid)

            return S()

    readme = extend_readme(HUB, tmp_path, tmp_path, "v1.4.0", ["dedup"], "2026-11-20", Reg())
    assert (
        "- `imos-pool`: IMOS cite" in readme and "amy-pool`: " not in readme.split("Please also")[1]
    )
    assert "### Acknowledgements (pretrain-pool)" in readme
    text = extend_croissant_text(json.dumps(root), tmp_path, HUB, "v1.4.0", "2026-11-20")
    assert json.loads(text)["version"] == "1.4.0" and text.endswith("\n")
    assert "built from 21 source(s)" in text


def test_attribution_from_the_ingest_spec_joins_the_citation(tmp_path) -> None:
    from marinedata.release_publish_pool_extend import with_attributions

    (tmp_path / "a.yaml").write_text(
        "attribution: >-\n  Data was sourced from X -\n  enabled by Y.\n"
    )
    (tmp_path / "b.yaml").write_text("attribution: cite b\n")
    out = with_attributions(["a", "b", "c"], {"a": "A cite.", "b": "cite b"}, tmp_path)
    assert out == {"a": "A cite. Data was sourced from X - enabled by Y.", "b": "cite b"}


def test_version_row_after_a_previous_extension_has_no_built_date() -> None:
    hub = HUB.replace(", built 2026-11-15", "")
    out = _card(hub=hub)
    assert "| Current version | v1.4.0, published 2026-11-20 |" in out


def test_local_readme_sources_entry_does_not_duplicate_the_hub_entry() -> None:
    pool = POOL_README.replace(
        "dataset_info:\n",
        "- config_name: sources\n  data_files:\n  - split: train\n"
        "    path: data/sources/train-*.parquet\ndataset_info:\n",
    ).replace(
        "---\nbody",
        "- config_name: sources\n  splits:\n  - name: train\n    num_examples: 5\n---\nbody",
    )
    out = _card(pool_readme=pool)
    assert out.count("- config_name: sources") == HUB.count("- config_name: sources")


def test_required_acknowledgement_of_a_source_already_on_the_card_is_kept(
    tmp_path, monkeypatch
) -> None:
    import pyarrow as pa
    import pyarrow.parquet as pq

    from marinedata import release_publish_pool_extend as mod

    specs = tmp_path / "specs"
    specs.mkdir()
    (specs / "amy-pool.yaml").write_text("attribution: Data was sourced from Amy.\n")
    monkeypatch.setattr(mod, "SPECS_DIR", specs)
    rel = tmp_path / "rel"
    (rel / "data" / "sources").mkdir(parents=True)
    pq.write_table(pa.table({"source_id": ["a"] * 5}), rel / "data/sources/train-v140-0.parquet")
    (rel / "CARD_SECTION.md").write_text(SECTION)
    (rel / "README.md").write_text(POOL_README)
    (rel / "RELEASE.json").write_text(json.dumps({"configs": {"pretrain-pool": {"train": 30}}}))

    class Reg:
        def source(self, sid):
            class S:
                citation = f"cite {sid}"

            return S()

    out = mod.extend_readme(HUB, rel, rel, "v1.4.0", ["dedup"], "2026-11-20", Reg())
    block = out.split("### Acknowledgements (pretrain-pool)")[1].split("\n## ")[0]
    assert "- `amy-pool`: cite amy-pool Data was sourced from Amy." in block  # already on the Hub
