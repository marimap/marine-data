"""IMOS first wave (r35): region map, pilot reuse, pool table, plan-d, numbered grids. Offline."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import pytest
from PIL import Image

from marinedata.curate.pool_plan import load_plan
from marinedata.pool_imos_grids import write_grids
from marinedata.pool_imos_manifest import CAMPAIGNS, region_for_campaign
from marinedata.pool_imos_wave import append_timing, pool_table, seed_from_pilot, with_regions

REGISTRY = Path(__file__).resolve().parents[1] / "registry/pool-plans"


def test_region_map_covers_every_campaign() -> None:
    got = {c: region_for_campaign(c) for c in CAMPAIGNS}
    assert sum(v == "WA/EIO" for v in got.values()) == 7
    assert all(v == "WA/EIO" for c, v in got.items() if c.startswith(("Ningaloo", "ScottReef")))
    assert {v for c, v in got.items() if not c.startswith(("Ningaloo", "ScottReef"))} == {
        "GBR/Australia"
    }


def test_plan_d_is_plan_c_plus_imos() -> None:
    c, d = load_plan(REGISTRY / "plan-c.yaml"), load_plan(REGISTRY / "plan-d.yaml")
    assert d.pop("name") == "plan-d" and c.pop("name") == "plan-c"
    rules = d["low_visibility_rules"]
    assert rules.pop("imos-auv-pool") == rules["seatizen-sessions"]
    assert c == d


def test_seed_from_pilot_links_images_and_copies_log(tmp_path: Path) -> None:
    pilot, wave = tmp_path / "pilot", tmp_path / "wave"
    img = pilot / "images/imos-auv-pool/ab/abc.jpg"
    img.parent.mkdir(parents=True)
    img.write_bytes(b"x")
    (pilot / "fetch-status.jsonl").write_text('{"id": "k"}\n')
    assert seed_from_pilot(pilot, wave) == 1
    assert (wave / "images/imos-auv-pool/ab/abc.jpg").read_bytes() == b"x"
    assert (wave / "fetch-status.jsonl").read_text() == '{"id": "k"}\n'
    (wave / "fetch-status.jsonl").write_text("more\n")  # a resumed run never re-seeds
    assert seed_from_pilot(pilot, wave) == 0
    assert (wave / "fetch-status.jsonl").read_text() == "more\n"


def _row(campaign: str, i: int) -> dict:
    return {
        "id": f"k{i}",
        "campaign": campaign,
        "dive": "d",
        "region": "x",
        "status": "fetched",
        "excluded_reason": None,
        "image_path": f"images/{i}.jpg",
        "image_sha256": f"s{i}",
        "timestamp": "2012-03-01T01:02:03",
        "split_group": f"imos-auv/{campaign}/d",
    }


def test_pool_table_schema_and_regions() -> None:
    rows = with_regions([_row("Ningaloo201203", 1), _row("GBR201102", 2)])
    t = pool_table(rows)
    assert [r["region"] for r in t] == ["WA/EIO", "GBR/Australia"]
    assert (
        t[0]["license"] == "CC-BY-4.0" and t[0]["tier"] == "T1_PERMISSIVE" and t[0]["year"] == 2012
    )
    assert t[0]["source_id"] == "imos-auv-pool" and t[0]["tdm_signal"] == "none"


def test_append_timing_accumulates(tmp_path: Path) -> None:
    p = tmp_path / "t.json"
    append_timing(p, {"wall_s": 1})
    assert len(append_timing(p, {"wall_s": 2})) == 2 and len(json.loads(p.read_text())) == 2


def test_grids_numbered_blind_and_indexed(tmp_path: Path) -> None:
    pool = tmp_path / "pool"
    pool.mkdir()
    sample = []
    for i in range(7):
        rel = f"images/{i}.jpg"
        (pool / "images").mkdir(exist_ok=True)
        Image.new("RGB", (80, 60), (i * 30, 90, 90)).save(pool / rel)
        sample.append(
            {
                "group": "kept" if i < 4 else "dropped",
                "item_id": f"s{i}",
                "relative_path": rel,
                "excluded_reason": "" if i < 4 else "low_visibility",
            }
        )
    out = tmp_path / "out"
    paths = write_grids(
        sample, pool, out, {f"s{i}": f"id{i}" for i in range(7)}, per_grid=3, cols=3, tile=60
    )
    assert [p.name for p in paths] == [f"r35-audit-grid-0{i}.jpg" for i in (1, 2, 3)]
    assert all(p.stat().st_size <= 2_000_000 for p in paths)
    rows = list(csv.DictReader((out / "r35-audit-grid-index.tsv").open(), delimiter="\t"))
    assert [r["tile"] for r in rows] == [str(i) for i in range(1, 8)]
    assert rows[4]["id"] == "id4" and rows[4]["group"] == "dropped" and rows[4]["grid"] == "2"
    with pytest.raises(ValueError):
        write_grids(sample[:1], pool, out, {}, max_bytes=10)
