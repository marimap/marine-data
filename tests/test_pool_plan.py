"""plan-C: per-source row cap spread across split_group, plan yaml, fetch-rows kinds (r13)."""

from __future__ import annotations

from collections import Counter
from pathlib import Path

import pyarrow as pa
import pytest

from marinedata.curate.config import load_curation_config
from marinedata.curate.pool_fetch_rows import build_fetch_rows, fetch_row, kind_counts
from marinedata.curate.pool_plan import CAP_REASON, apply_source_row_caps, load_plan, spread_pick
from marinedata.curate.pool_select import select_pool_tables
from marinedata.gates.pool_config import PoolConfig

ROOT = Path(__file__).resolve().parents[1]


def test_spread_is_round_robin_and_not_head_of_table():
    ids = [f"r{i}" for i in range(100)]
    groups = ["big"] * 90 + ["a"] * 5 + ["b"] * 5  # head-of-table would be all "big"
    got = spread_pick(ids, groups, 20, seed=0)
    c = Counter(groups[i] for i in got)
    assert len(got) == 20 and c["a"] == 5 and c["b"] == 5 and c["big"] == 10


def test_spread_deterministic_and_order_independent():
    ids = [f"r{i}" for i in range(60)]
    groups = [f"g{i % 6}" for i in range(60)]
    a = spread_pick(ids, groups, 25, seed=3)
    perm = list(reversed(range(60)))
    b = spread_pick([ids[i] for i in perm], [groups[i] for i in perm], 25, seed=3)
    assert {ids[i] for i in a} == {ids[perm[j]] for j in b}
    assert a == spread_pick(ids, groups, 25, seed=3)
    assert {ids[i] for i in a} != {ids[i] for i in spread_pick(ids, groups, 25, seed=4)}
    assert (
        max(Counter(groups[i] for i in a).values()) - min(Counter(groups[i] for i in a).values())
        <= 1
    )


def test_cap_larger_than_rows_keeps_all_and_none_group_ok():
    assert spread_pick(["a", "b"], [None, None], 5, 0) == [0, 1]
    assert len(spread_pick(["a", "b", "c"], [None, None, "g"], 2, 0)) == 2


def test_apply_caps_only_listed_sources_and_does_not_mutate():
    reason = [None] * 10 + ["thin_k2"] + [None] * 4
    src = ["s1"] * 11 + ["s2"] * 4
    ids = list(range(15))
    before = list(reason)
    out, cut = apply_source_row_caps(reason, src, ids, ["g"] * 15, {"s1": 4}, 0)
    assert reason == before and cut == {"s1": 6}
    assert out.count(CAP_REASON) == 6 and out[11:] == [None] * 4 and out[10] == "thin_k2"


def test_load_plan_validates(tmp_path):
    p = tmp_path / "p.yaml"
    p.write_text("source_max_rows: {a: 3}\nname: x\n")
    assert load_plan(p)["source_max_rows"] == {"a": 3}
    assert load_plan(p)["excluded_sources"] == {} and load_plan(p)["low_visibility_rules"] == {}
    p.write_text("low_visibility_rules: {a: {nope: 1}}\n")
    with pytest.raises(ValueError):
        load_plan(p)
    p.write_text("source_max_rows: {a: 0}\n")
    with pytest.raises(ValueError):
        load_plan(p)
    p.write_text("source_max_row: {a: 3}\n")
    with pytest.raises(ValueError):
        load_plan(p)


def test_shipped_plan_c():
    plan = load_plan(ROOT / "registry/pool-plans/plan-c.yaml")
    assert plan["source_max_rows"] == {"seatizen-sessions": 15000, "sweet-corals-pool": 40000}
    rule = plan["low_visibility_rules"]["seatizen-sessions"]
    assert set(rule) == {"laplacian_var", "rms_contrast"}
    assert plan["excluded_sources"] == {"belize-deac-pool": "out_of_scope_open_water_camera"}


def table(n_per_site: dict[str, int], source: str, region: str) -> pa.Table:
    rows = [
        (f"{site}/{i}.jpg", source, region, -10.0 - j * 0.01 - i * 0.001, 140.0 + j * 0.01,
         f"{source}/{site}", None)
        for j, (site, n) in enumerate(n_per_site.items())
        for i in range(n)
    ]  # fmt: skip
    cols = ["id", "source_id", "region", "lat", "lon", "split_group", "excluded_reason"]
    return pa.table({c: [r[k] for r in rows] for k, c in enumerate(cols)})


def test_select_applies_plan_cap_before_share_caps():
    cfg = load_curation_config(ROOT / "registry/curation.yaml")
    a = table({"s1": 30, "s2": 30, "s3": 3}, "src-a", "R1")
    b = table({"t1": 40}, "src-b", "R2")
    c = table({"u1": 40}, "src-c", "R3")
    t = pa.concat_tables([a, b, c])
    pool_cfg = PoolConfig(seed=0)
    _, base = select_pool_tables(t, cfg, pool_cfg=pool_cfg, apply_cap=False)
    out, summ = select_pool_tables(
        t, cfg, pool_cfg=pool_cfg, apply_cap=False, source_max_rows={"src-a": 12}
    )
    assert summ["by_source"]["src-a"] == 12 and summ["plan_rows_cut"] == {
        "src-a": base["by_source"]["src-a"] - 12
    }
    assert summ["by_source"]["src-b"] == base["by_source"]["src-b"]  # uncapped source untouched
    sel = [
        g
        for g, s in zip(out["split_group"].to_pylist(), out["selected"].to_pylist(), strict=True)
        if s
    ]
    got = Counter(g for g in sel if g.startswith("src-a"))
    assert set(got) >= {"src-a/s1", "src-a/s2", "src-a/s3"} and got["src-a/s3"] == 3


def test_fetch_row_kinds():
    pg = {
        "id": "877574/a-001.jpg", "source_id": "pangaea-roelfsema-pool",
        "dataset_id": "PANGAEA.877574",
        "url": "https://hs.pangaea.de/Images/Benthos/Great_Barrier_Reef/CCMR/X/a-001.jpg",
        "member": "877574/a-001.jpg",
    }  # fmt: skip
    r = fetch_row(pg)
    assert (r["kind"], r["member"], r["item_id"]) == ("zip_stream", "a-001.jpg", "877574/a-001.jpg")
    assert r["url"] == "https://download.pangaea.de/dataset/877574/allfiles.zip"
    z = fetch_row({"id": "x", "source_id": "b", "url": "https://d/1", "member": "Z.zip#A/b.JPG"})
    assert z["kind"] == "zip_member"
    assert (
        fetch_row({"id": "x", "source_id": "n", "url": None, "member": "images/x.jpg"})["kind"]
        == "tar_stream"
    )
    assert (
        fetch_row(
            {"id": "x", "source_id": "h", "url": "https://hf/resolve/x.jpg", "member": "x.jpg"}
        )["kind"]
        == "file"
    )


def test_build_fetch_rows_selected_only_and_counts():
    t = pa.table(
        {"id": ["a", "b"], "source_id": ["h", "h"], "url": ["https://hf/a.jpg", "https://hf/b.jpg"],
         "member": ["a.jpg", "b.jpg"]}
    )  # fmt: skip
    rows = build_fetch_rows(t, [True, False])
    assert rows["item_id"].to_pylist() == ["a"] and kind_counts(rows) == {"h": {"file": 1}}


def test_plan_p5_informational_validated(tmp_path):
    from marinedata.curate.pool_plan import load_plan

    f = tmp_path / "p.yaml"
    f.write_text(
        "name: x\np5:\n  dropped_reef: informational\n  decided_by: m\n"
        "  date: '2026-11-16'\n  reason: r\n"
    )
    assert load_plan(f)["p5"]["dropped_reef"] == "informational"
    f.write_text("name: x\n")
    assert load_plan(f)["p5"] == {}
    f.write_text("name: x\np5:\n  dropped_reef: informational\n")
    with pytest.raises(ValueError):
        load_plan(f)
    f.write_text("name: x\np5:\n  dropped_reef: lenient\n")
    with pytest.raises(ValueError):
        load_plan(f)
