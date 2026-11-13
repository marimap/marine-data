"""r6: pool metadata ids must be unique per source (sweet-corals basenames were not)."""

from __future__ import annotations

import pyarrow as pa
import pytest

from marinedata.curate.pool_select import assert_unique_ids


def _t(ids: list[str], source: str = "sweet-corals-pool") -> pa.Table:
    return pa.table({"source_id": [source] * len(ids), "id": ids})


def test_basename_ids_with_repeats_raise() -> None:
    members = ["siteA/raw/Q1/GP001.JPG", "siteB/raw/Q1/GP001.JPG", "siteA/raw/Q1/GP002.JPG"]
    with pytest.raises(ValueError, match=r"1 duplicate .*GP001"):
        assert_unique_ids(_t([m.rsplit("/", 1)[-1] for m in members]))


def test_member_path_ids_pass_and_same_id_across_sources_is_fine() -> None:
    members = ["siteA/raw/Q1/GP001.JPG", "siteB/raw/Q1/GP001.JPG"]
    assert_unique_ids(_t(members))
    assert_unique_ids(pa.concat_tables([_t(["a.jpg"]), _t(["a.jpg"], source="other")]))
