"""curate select: K2' thinning, held-out, platform/depth/no_gps filters, caps, audit, config."""

from __future__ import annotations

import csv
import json

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from marinedata.cli import build_parser
from marinedata.curate.audit import write_audit
from marinedata.curate.config import (
    CurationConfigError,
    ThinConfig,
    from_dict,
    load_curation_config,
)
from marinedata.curate.select import (
    heldout_keys_from_coco,
    run_select,
    select_table,
)
from marinedata.gates.pool_caps import PoolCapError, apply_caps
from marinedata.gates.pool_config import PoolConfig

CFG = load_curation_config()
PROFILE = CFG.profile("seatizen")
DEG = 2.0 / 111320.0  # about 2 m of latitude


def _meta(rows: list[tuple]) -> pa.Table:
    """rows: (FileName, lat, lon, published)"""
    return pa.table(
        {
            "FileName": [r[0] for r in rows],
            "relative_file_path": [("x/" + r[0]) if r[3] else None for r in rows],
            "frames_doi": ["https://doi.org/10.5281/zenodo.1"] * len(rows),
            "GPSLatitude": [r[1] for r in rows],
            "GPSLongitude": [r[2] for r in rows],
        }
    )


def _name(session: str, i: int) -> str:
    return f"{session}_{i:05d}.JPG"


SCUBA = "20210101_REU-Site-A_scuba"
ASV = "20210102_MUS-Site-B_ASV-01"
UAV = "20210103_REU-Site-C_UAV-01"


def _reasons(out: pa.Table) -> dict[str, str | None]:
    return dict(zip(out["item_id"].to_pylist(), out["excluded_reason"].to_pylist(), strict=True))


def test_thinning_keeps_one_per_cell_per_session_and_never_drops_rows():
    rows = [(_name(SCUBA, i), -21.0, 55.0, True) for i in range(5)]  # one cell
    rows += [(_name(SCUBA, 10 + i), -21.0 + DEG * 10 * (i + 1), 55.0, True) for i in range(3)]
    rows += [(_name(ASV, i), -21.0, 55.0, True) for i in range(4)]  # same cell, other session
    per_session = CFG.__class__(**{**CFG.__dict__, "thin": ThinConfig(grid_m=2.0, scope="session")})
    out, summary = select_table(_meta(rows), PROFILE, per_session, apply_cap=False)
    assert out.num_rows == len(rows)
    assert summary["selected"] == 1 + 3 + 1  # 1 cell + 3 cells + 1 (other session, same cell)
    assert summary["excluded"] == {"thin_k2": 4 + 3}
    assert all(r for r in _reasons(out).values() if r) and len(_reasons(out)) == len(rows)


def test_registry_default_thinning_is_one_global_grid():
    assert CFG.thin.scope == "global"


def test_thin_global_scope_merges_sessions_and_grid_is_yaml():
    rows = [(_name(SCUBA, 0), -21.0, 55.0, True), (_name(ASV, 0), -21.0, 55.0, True)]
    glob = from_dict(
        {
            "thin": {"grid_m": 2.0, "scope": "global"},
            "profiles": {"seatizen": {**json.loads(json.dumps(_raw_profile()))}},
            "region_map": CFG.region_map,
        }
    )
    assert (
        select_table(_meta(rows), glob.profile("seatizen"), glob, apply_cap=False)[1]["selected"]
        == 1
    )
    # a 1000 m grid collapses 10 m-apart frames; the default 2 m keeps them
    far = [(_name(SCUBA, i), -21.0 + DEG * 5 * i, 55.0, True) for i in range(4)]
    coarse = from_dict({"thin": {"grid_m": 1000.0}, "profiles": {"seatizen": _raw_profile()}})
    assert select_table(_meta(far), PROFILE, CFG, apply_cap=False)[1]["selected"] == 4
    assert (
        select_table(_meta(far), coarse.profile("seatizen"), coarse, apply_cap=False)[1]["selected"]
        == 1
    )


def _raw_profile() -> dict:
    import dataclasses

    d = dataclasses.asdict(PROFILE)
    d["exclude_platforms"] = list(d["exclude_platforms"])
    return d


def test_determinism_same_seed_same_selection_other_seed_differs():
    rows = [(_name(SCUBA, i), -21.0, 55.0, True) for i in range(40)]
    a = select_table(_meta(rows), PROFILE, CFG, apply_cap=False)[0]
    b = select_table(_meta(rows), PROFILE, CFG, apply_cap=False)[0]
    assert a.equals(b)
    other = from_dict({"seed": 9, "profiles": {"seatizen": _raw_profile()}})
    c = select_table(_meta(rows), other.profile("seatizen"), other, apply_cap=False)[0]
    assert not a.equals(c)


def test_filters_unpublished_platform_no_gps_and_reason_order():
    rows = [
        (_name(SCUBA, 0), -21.0, 55.0, True),
        (_name(SCUBA, 1), -21.5, 55.0, False),  # unpublished
        (_name(UAV, 0), -21.0, 56.0, True),  # UAV
        (_name(ASV, 0), None, None, True),  # no gps
        (_name(ASV, 1), 0.0, 0.0, True),  # 0,0 = no gps
        ("garbage.jpg", -21.0, 55.0, True),
    ]
    out, summary = select_table(_meta(rows), PROFILE, CFG, apply_cap=False)
    assert summary["excluded"] == {"no_gps": 2, "platform": 1, "unpublished": 1, "unparsed_id": 1}
    assert summary["selected"] == 1
    assert out["region"].to_pylist()[0] == "WIO"


def test_depth_filter_from_yaml():
    raw = _raw_profile() | {"depth_col": "depth", "depth_range_m": [0, 30]}
    cfg = from_dict({"profiles": {"seatizen": raw}})
    t = _meta([(_name(SCUBA, i), -21.0 + DEG * 10 * i, 55.0, True) for i in range(3)])
    t = t.append_column("depth", pa.array([5.0, 50.0, None]))
    out, summary = select_table(t, cfg.profile("seatizen"), cfg, apply_cap=False)
    assert summary["excluded"] == {"depth": 1}  # None depth is not filtered (no evidence)
    assert _reasons(out)[_name(SCUBA, 1)] == "depth"


def test_heldout_session_key_matches_casefold_and_index(tmp_path):
    coco = tmp_path / "seg.json"
    coco.write_text(json.dumps({"images": [{"file_name": "20210101_REU-Site-A_SCUBA_00001.jpg"}]}))
    keys = heldout_keys_from_coco(coco, PROFILE)
    assert keys == {"session:20210101_reu-site-a_scuba"}
    rows = [(_name(SCUBA, 0), -21.0, 55.0, True), (_name(ASV, 0), -21.0, 55.0, True)]
    out, summary = select_table(_meta(rows), PROFILE, CFG, heldout=keys, apply_cap=False)
    assert _reasons(out)[_name(SCUBA, 0)] == "heldout" and summary["selected"] == 1
    doi = {"doi:https://doi.org/10.5281/zenodo.1"}
    assert select_table(_meta(rows), PROFILE, CFG, heldout=doi, apply_cap=False)[1]["selected"] == 0


def test_caps_single_source_raises_and_is_recorded_when_skipped():
    rows = [(_name(SCUBA, 0), -21.0, 55.0, True)]
    with pytest.raises(PoolCapError, match="source_id"):
        select_table(_meta(rows), PROFILE, CFG)
    assert select_table(_meta(rows), PROFILE, CFG, apply_cap=False)[1]["caps"].startswith("skipped")


def test_caps_applied_with_enough_sources_and_regions():
    # 4 sources x 3 regions through apply_caps; select wires reasons back onto rows
    regions = ("A", "B", "C")
    rows = [
        {
            "image_sha256": f"{i:064x}",
            "source_id": f"s{i % 4}",
            "region": regions[i % 3],
            "excluded_reason": None,
        }
        for i in range(120)
    ]
    out = apply_caps(rows, PoolConfig())
    live = [r for r in out if not r["excluded_reason"]]
    assert (
        live and max(sum(r["region"] == g for r in live) for g in regions) <= 0.35 * len(live) + 1
    )


def _grid(spec):
    return [
        {"image_sha256": f"{i:064x}", "source_id": s, "region": g, "excluded_reason": None}
        for i, (s, g) in enumerate(spec)
    ]


def test_apply_caps_never_returns_an_empty_or_over_cap_pool(monkeypatch):
    from marinedata.gates import pool_caps

    rows = _grid([("a", "X")] * 10 + [("b", "Y")] * 10 + [("c", "Z")] * 10 + [("d", "Z")] * 10)
    out = apply_caps(rows, PoolConfig())
    live = [r for r in out if not r["excluded_reason"]]
    assert live and len(out) == len(rows)
    # the trim cannot converge in zero rounds: the post-check raises with the numbers
    monkeypatch.setattr(pool_caps, "MAX_ROUNDS", 0)
    with pytest.raises(PoolCapError, match=r"50.0%.*jointly infeasible"):
        apply_caps(rows, PoolConfig())


def test_require_feasible_raises_on_an_emptied_pool():
    from marinedata.gates.pool_caps import _require_feasible

    emptied = [{**r, "excluded_reason": "cap_region"} for r in _grid([("a", "X")] * 3)]
    with pytest.raises(PoolCapError, match=r"all 3 retained rows were trimmed"):
        _require_feasible(emptied, live_before=3, cfg=PoolConfig())
    _require_feasible([], live_before=0, cfg=PoolConfig())  # nothing retained to begin with


def test_run_select_writes_files_and_audit_sheet(tmp_path):
    rows = [(_name(SCUBA, i), -21.0 + DEG * 10 * i, 55.0, True) for i in range(6)]
    rows += [(_name(UAV, i), -21.0, 56.0 + i, True) for i in range(3)]
    meta = tmp_path / "m.parquet"
    pq.write_table(_meta(rows), meta)
    summary = run_select([meta], tmp_path / "out", PROFILE, CFG, apply_cap=False)
    sel = pq.read_table(tmp_path / "out" / "selection.parquet")
    assert sel.num_rows == 9 and summary["selected"] == 6
    n = write_audit(tmp_path / "out" / "selection.parquet", tmp_path / "audit.tsv", 2, 0)
    lines = list(csv.DictReader((tmp_path / "audit.tsv").open(), delimiter="\t"))
    assert n == len(lines) == 2 + 2
    assert {r["group"] for r in lines} == {"selected", "platform"}
    write_audit(tmp_path / "out" / "selection.parquet", tmp_path / "audit2.tsv", 2, 0)
    assert (tmp_path / "audit.tsv").read_text() == (tmp_path / "audit2.tsv").read_text()


def test_csv_input_and_cli_registered(tmp_path):
    p = tmp_path / "m.csv"
    p.write_text(
        "FileName,relative_file_path,frames_doi,GPSLatitude,GPSLongitude\n"
        f"{_name(SCUBA, 0)},x/a.jpg,d,-21.0,55.0\n"
    )
    assert run_select([p], tmp_path / "o", PROFILE, CFG, apply_cap=False)["selected"] == 1
    args = build_parser().parse_args(
        ["curate", "select", "--meta", str(p), "--profile", "seatizen", "--out", str(tmp_path)]
    )
    assert args.curate_command == "select"


def test_config_rejects_unknown_keys_and_bad_values():
    with pytest.raises(CurationConfigError):
        from_dict({"nope": 1})
    with pytest.raises(CurationConfigError):
        from_dict({"thin": {"grid": 2}})
    with pytest.raises(CurationConfigError):
        from_dict({"thin": {"grid_m": 0}})
    with pytest.raises(CurationConfigError):
        CFG.profile("missing")
