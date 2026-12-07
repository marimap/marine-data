"""``curate select-pool``: cross-source selection on tiny synthetic tables (r3, offline)."""

from __future__ import annotations

from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from marinedata.cli import main
from marinedata.curate.config import load_curation_config
from marinedata.curate.pool_select import select_pool_tables
from marinedata.gates.pool_config import PoolConfig


def _rows(source: str, region: str, n: int, *, gps: bool = False, group: str = "g") -> list[dict]:
    return [
        {
            "id": f"{source}-{i}",
            "source_id": source,
            "region": region,
            "lat": (10.0 + i * 0.001) if gps else None,
            "lon": (20.0 + i * 0.001) if gps else None,
            "split_group": f"{group}/{i % 3}",
            "excluded_reason": "",
        }
        for i in range(n)
    ]


def _table(*parts: list[dict]) -> pa.Table:
    return pa.Table.from_pylist([r for p in parts for r in p])


CFG = load_curation_config(None)
POOL = PoolConfig(max_source_share=0.4, max_region_share=0.4)


def test_caps_hold_across_sources_and_regions() -> None:
    t = _table(_rows("a", "R1", 100), _rows("b", "R2", 100), _rows("c", "R3", 40))
    out, s = select_pool_tables(t, CFG, pool_cfg=POOL)
    assert s["caps"] == "applied" and s["cap_error"] is None
    assert max(s["by_source"].values()) <= 0.4 * s["selected"] + 1e-9
    assert out.num_rows == 240, "no row is ever dropped"
    assert {r for r in out.column("excluded_reason").to_pylist() if r} <= {
        "cap_source",
        "cap_region",
    }


def test_existing_reason_heldout_and_gps_thinning() -> None:
    a = _rows("a", "R1", 10, gps=True)
    a[0] = {**a[0], "excluded_reason": "platform_UAV"}
    a[1] = {**a[1], "lat": a[2]["lat"], "lon": a[2]["lon"]}  # same 2 m cell as row 2
    b = _rows("b", "R2", 5, group="seatizen-session")
    held = frozenset({"session:0"})  # b-rows' group is seatizen-session/<i%3>
    out, s = select_pool_tables(
        _table(a, b), CFG, heldout=held, pool_cfg=PoolConfig(), apply_cap=False
    )
    reasons = dict(
        zip(
            out.column("item_id").to_pylist(),
            out.column("excluded_reason").to_pylist(),
            strict=True,
        )
    )
    assert reasons["a-0"] == "platform_UAV"
    assert "thin_k2" in {reasons["a-1"], reasons["a-2"]} and None in {
        reasons["a-1"],
        reasons["a-2"],
    }
    assert reasons["b-0"] == "heldout" and reasons["b-3"] == "heldout" and reasons["b-1"] is None
    assert s["caps"].startswith("skipped")


def test_cap_failure_is_reported_not_swallowed() -> None:
    t = _table(_rows("a", "R1", 50), _rows("b", "R2", 50))  # 2 sources cannot satisfy 40 %
    out, s = select_pool_tables(t, CFG, pool_cfg=POOL)
    assert s["cap_error"] and "cannot satisfy" in s["cap_error"]
    assert s["selected"] == 100 and out.num_rows == 100


def test_cli_writes_selection_and_summary(tmp_path: Path, capsys) -> None:
    meta = tmp_path / "m.parquet"
    pq.write_table(_table(_rows("a", "R1", 10), _rows("b", "R2", 10), _rows("c", "R3", 10)), meta)
    out = tmp_path / "o"
    assert main(["curate", "select-pool", "--meta", str(meta), "--out", str(out), "--no-caps"]) == 0
    assert (out / "selection.parquet").exists() and (out / "selection-summary.json").exists()
    assert '"selected": 30' in capsys.readouterr().out


def test_excluded_source_gets_reason_and_never_selected() -> None:
    t = _table(
        _rows("a", "R1", 30), _rows("b", "R2", 30), _rows("c", "R3", 30), _rows("x", "R4", 30)
    )
    out, _ = select_pool_tables(
        t,
        CFG,
        pool_cfg=POOL,
        excluded_sources={"x": "out_of_scope_open_water_camera"},
    )
    rows = out.to_pylist()
    x = [r for r in rows if r["source_id"] == "x"]
    assert len(x) == 30 and {r["excluded_reason"] for r in x} == {"out_of_scope_open_water_camera"}
    assert not any(r["selected"] for r in x) and out.num_rows == 120


def test_pinned_rows_survive_a_binding_cap_and_allotments_admit_up_to_their_limit() -> None:
    from marinedata.curate.select import surrogate_sha

    t = _table(_rows("a", "R1", 100), _rows("b", "R2", 100), _rows("c", "R3", 40))
    pinned = frozenset(surrogate_sha("a", f"a-{i}") for i in range(70))
    out, _ = select_pool_tables(t, CFG, pool_cfg=POOL, pinned=pinned)
    kept = {
        i
        for i, ok in zip(
            out.column("item_id").to_pylist(), out.column("selected").to_pylist(), strict=True
        )
        if ok
    }
    assert {f"a-{i}" for i in range(70)} <= kept, "pinned rows are never trimmed"
    allot = {"source": {"b": {"allotted": 10}}, "region": {}}
    _, s2 = select_pool_tables(t, CFG, pool_cfg=POOL, allotments=allot)
    assert s2["by_source"]["b"] == 10 and s2["excluded_by_source"]["b"]["allotment_source"] == 90
