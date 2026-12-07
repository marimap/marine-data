"""Temporal thinning for fixed cameras without GPS (r4, offline)."""

from __future__ import annotations

from datetime import datetime, timedelta

import pyarrow as pa

from marinedata.curate.config import CurationConfig, TemporalThin
from marinedata.curate.pool_select import select_pool_tables
from marinedata.curate.thin_temporal import camera_key, parse_capture_time, thin_temporal
from marinedata.gates.pool_config import PoolConfig


def _id(cam: str, minute: int) -> str:
    t = datetime(2018, 3, 17, 7, 0, 0) + timedelta(minutes=minute)
    return f"{cam}.zip#{cam}/{cam}__{t:%Y-%m-%d__%H-%M-%S}(1).JPG"


def test_parse_name_column_and_failure() -> None:
    assert parse_capture_time(_id("ARH", 46)) == datetime(2018, 3, 17, 7, 46, 0)
    assert parse_capture_time("x.jpg", "2020-01-02 03:04:05") == datetime(2020, 1, 2, 3, 4, 5)
    assert parse_capture_time("a__2018-13-40__99-00-00.jpg") is None
    assert parse_capture_time("nothing.jpg", "garbage") is None
    assert camera_key(_id("ARH", 0), "g/x") == "ARH"
    assert camera_key("plain.jpg", "g/x") == "g/x"


def test_interval_thinning_is_per_camera_and_greedy() -> None:
    ids = [_id("A", m) for m in (0, 15, 30, 45, 60, 75)] + [_id("B", 0), _id("B", 15)]
    keys = [camera_key(i, None) for i in ids]
    times = [parse_capture_time(i) for i in ids]
    got = thin_temporal(ids, keys, times, 30)
    assert got == [
        None,
        "thin_temporal",
        None,
        "thin_temporal",
        None,
        "thin_temporal",
        None,
        "thin_temporal",
    ]


def test_unparseable_time_is_excluded_not_dropped() -> None:
    got = thin_temporal(["a", "b"], ["k", "k"], [datetime(2020, 1, 1), None], 5)
    assert got == [None, "no_capture_time"]


def _table(ids: list[str]) -> pa.Table:
    return pa.Table.from_pylist(
        [
            {
                "id": i,
                "source_id": "cam",
                "region": "R",
                "lat": None,
                "lon": None,
                "split_group": "g/x",
                "excluded_reason": "",
            }
            for i in ids
        ]
    )


def test_select_pool_applies_rule_deterministically() -> None:
    cfg = CurationConfig(pool_thin={"cam": TemporalThin(min_interval_min=60)})
    ids = [_id("A", m) for m in range(0, 240, 15)] + ["weird.jpg"]
    pool = PoolConfig(max_source_share=1.0, max_region_share=1.0)
    out1, s1 = select_pool_tables(_table(ids), cfg, pool_cfg=pool)
    out2, _ = select_pool_tables(_table(list(reversed(ids))), cfg, pool_cfg=pool)
    assert s1["selected"] == 4
    assert s1["excluded"] == {"no_capture_time": 1, "thin_temporal": 12}
    sel = lambda t: sorted(  # noqa: E731
        r["item_id"] for r in t.to_pylist() if r["selected"]
    )
    assert sel(out1) == sel(out2)
