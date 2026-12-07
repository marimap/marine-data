from __future__ import annotations

import pytest

from marinedata.pool_card_merge import CardMergeError
from marinedata.pool_card_totals import (
    add_config_row,
    add_licensing_rows,
    add_versions_block,
    bump_croissant,
    new_source_count,
    pool_regions,
    pool_sources,
    update_card_totals,
)

SECTION = """## Attribution (pretrain-pool)

| Source | Record | Creator | Licence | Images |
|---|---|---|---|---:|
| zed-pool | [x](https://x) | A | [CC0-1.0](https://cc/0) | 5 |
| zed-pool | [y](https://y) | A | [CC0-1.0](https://cc/0) | 5 |
| amy-pool | [z](https://z) | B | [CC-BY-4.0](https://cc/by4) | 7 |

**Excluded.** A region only it covered is empty in this release (here: Caribbean).

| Region | Images |
|---|---:|
| WIO | 7 |
| US Pacific | 10 |
"""

CARD = """---
configs: []
---

Intro paragraph; every row carries the image_sha256 and the licence and attribution of its source.

| Field | Value |
|---|---|
| Images | 100 (train 80) |
| Sources | 2, all permitting commercial use (MIT, CC BY 4.0) |

| `images` | Pixels | 100 | `a` | n |
| `coral-masks` | Frozen prior-release config (v1.0) | 5 | `a` | n |

## Licensing

| Source | Image licence | Annotation licence | Attribution | Class |
|---|---|---|---|---|
| `a` | MIT | MIT | A (MIT) | open |
| `b` | CC BY 4.0 | CC-BY-4.0 | B | open |

Credits: x.

## Versions and changelog

| Version | Date | Notes |
|---|---|---|
| v1.2.0 | 2026-11-01 | old |

**v1.2.0**

- old block

## Citation

```bibtex
  version = {1.2.0},
```
"""


def test_pool_sources_and_regions_are_parsed_from_the_section() -> None:
    assert pool_sources(SECTION) == {
        "zed-pool": ("CC0-1.0", "https://cc/0"),
        "amy-pool": ("CC-BY-4.0", "https://cc/by4"),
    }
    assert pool_regions(SECTION) == (["WIO", "US Pacific"], ["Caribbean"])


def test_update_card_totals_changes_every_stale_statement() -> None:
    out = update_card_totals(CARD, SECTION, "v1.3.0", "2026-11-16", 17, ["dedup", "licence"])
    assert "| Sources | 4, all permitting commercial use (MIT, CC BY 4.0, CC0 1.0) |" in out
    assert "| Unlabelled pool | 17 images (`pretrain-pool`, 2 sources, T0/T1" in out
    assert "adds 17 unlabelled images from 2 further sources." in out
    assert out.index("| `pretrain-pool` | Unlabelled pretraining | 17 (train 17) |") < out.index(
        "| `coral-masks` |"
    )
    assert "| `zed-pool` | [CC0 1.0](https://cc/0) |" in out
    block = out[out.index("**v1.3.0**") : out.index("**v1.2.0**")]
    assert "17 unlabelled images from 2 sources" in block
    assert "2 regions (WIO, US Pacific)" in block and "Caribbean is empty" in block
    assert "2 required gates passed (dedup, licence)" in block
    assert "  version = {1.3.0}," in out and "  version = {1.2.0}," not in out
    assert "- old block" in out  # earlier blocks stay


def test_sources_already_in_the_matrix_are_not_counted_twice() -> None:
    once = update_card_totals(CARD, SECTION, "v1.3.0", "2026-11-16", 17, ["x"])
    assert new_source_count(CARD, SECTION) == 2
    assert new_source_count(once, SECTION) == 0
    _, added = add_licensing_rows(once, pool_sources(SECTION))
    assert added == 0


@pytest.mark.parametrize(
    ("fn", "text"),
    [
        (lambda t: add_config_row(t, 1, ["a"]), "no frozen"),
        (lambda t: add_versions_block(t, "v1.3.0", "d", 1, ["a"], [], [], []), "no existing"),
        (lambda t: update_card_totals(t, SECTION, "v1.3.0", "d", 1, []), "Licensing"),
    ],
)
def test_missing_anchors_raise(fn, text) -> None:
    with pytest.raises(CardMergeError, match=text):
        fn("---\nx\n---\n\n## Versions and changelog\n\n| Version | Date | Notes |\n")


def test_a_second_run_for_the_same_tag_is_refused() -> None:
    once = update_card_totals(CARD, SECTION, "v1.3.0", "2026-11-16", 17, ["x"])
    with pytest.raises(CardMergeError, match="already has"):
        update_card_totals(once, SECTION, "v1.3.0", "2026-11-16", 17, ["x"])


def test_bump_croissant_sets_version_date_cite_and_description_counts() -> None:
    doc = {
        "description": "Data v1.2.0: 11 configurations built from 16 source(s), more.",
        "citeAs": "@misc{x,\n  version = {1.2.0},\n}",
        "version": "1.2.0",
        "datePublished": "2026-10-29",
        "name": "n",
    }
    out = bump_croissant(doc, "v1.3.0", "2026-11-16", 4)
    assert out["version"] == "1.3.0" and out["datePublished"] == "2026-11-16"
    assert "v1.3.0: 12 configurations built from 20 source(s)" in out["description"]
    assert "version = {1.3.0}" in out["citeAs"]
    assert doc["version"] == "1.2.0"  # input untouched
    with pytest.raises(CardMergeError):
        bump_croissant({**doc, "description": "no counts"}, "v1.3.0", "d", 1)
