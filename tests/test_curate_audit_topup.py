"""P5 top-up: deterministic sample from new rows, sheet = base + top-up, foreign rows refused."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from marinedata.curate.audit_ingest import AuditSheetError, TopupInput, ingest
from marinedata.curate.audit_pool import SHEET_COLUMNS
from marinedata.curate.audit_topup import (
    candidate_ids,
    image_resolver,
    new_release_ids,
    parse_spec,
    recorded_resolver,
    topup_sample,
    write_candidates,
)
from marinedata.gates.pool_config import PoolConfig, load_pool_config
from marinedata.gates.pool_load import read_rows

CFG: PoolConfig = load_pool_config(Path("registry/pool.yaml"))
SRC = "src-a"
SEED = 51001


def _fixture(tmp: Path):
    pool = tmp / "pool"
    rows = []
    for i in range(30):  # 0-9 base-kept (old), 10-24 new kept, 25-29 dropped (new tranche)
        sha = f"{SRC}-{i:03d}"
        rel = f"images/{SRC}/{sha}.jpg"
        (pool / rel).parent.mkdir(parents=True, exist_ok=True)
        (pool / rel).write_bytes(b"x")
        rows.append(
            {
                "image_sha256": sha,
                "source_id": SRC,
                "region": "R",
                "image_path": rel,
                "excluded_reason": "cascade:blurry" if i >= 25 else None,
                "split_group": "g",
            }
        )
    pq.write_table(pa.Table.from_pylist(rows), pool / "pool.parquet")
    (pool / "pool-context.json").write_text(json.dumps({"audits": {}}))
    rel_dir = tmp / "rel" / "data"
    rel_dir.mkdir(parents=True)
    new = [r["image_sha256"] for r in rows[10:25]]
    pq.write_table(pa.table({"image_sha256": new}), rel_dir / "train-v2-00000-of-00001.parquet")
    pq.write_table(pa.table({"image_sha256": ["old"]}), rel_dir / "train-v1-00000-of-00001.parquet")
    return pool, tmp / "rel", rows


def _write(path: Path, rows: list[dict]) -> Path:
    with path.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=SHEET_COLUMNS, delimiter="\t", lineterminator="\n")
        w.writeheader()
        w.writerows({c: r.get(c, "") for c in SHEET_COLUMNS} for r in rows)
    return path


def _setup(tmp: Path):
    pool, rel, _rows = _fixture(tmp)
    spec = parse_spec(f"{SRC}=4:2")
    ids = new_release_ids(rel, "v2")
    sample = topup_sample(read_rows(pool), ids, spec, SEED, image_resolver(pool, SRC, []))
    base = [
        {
            "group": "kept",
            "item_id": f"{SRC}-{i:03d}",
            "source_id": SRC,
            "verdict": "reef",
            "reviewer": "T",
        }
        for i in range(10)
    ]
    base_sheet = _write(tmp / "base.tsv", base)
    top = [{**s, "verdict": "reef", "reviewer": "T"} for s in sample]
    return pool, spec, sample, base_sheet, base, top


def test_topup_sample_is_deterministic_and_new_rows_only(tmp_path):
    pool, spec, sample, *_ = _setup(tmp_path)
    again = topup_sample(
        read_rows(pool),
        new_release_ids(tmp_path / "rel", "v2"),
        spec,
        SEED,
        image_resolver(pool, SRC, []),
    )
    assert sample == again
    kept = [s for s in sample if s["group"] == "kept"]
    dropped = [s for s in sample if s["group"] == "dropped"]
    assert (len(kept), len(dropped)) == (4, 2)
    assert all(10 <= int(s["item_id"][-3:]) < 25 for s in kept)  # none of the old rows
    other = topup_sample(
        read_rows(pool),
        new_release_ids(tmp_path / "rel", "v2"),
        spec,
        SEED + 1,
        image_resolver(pool, SRC, []),
    )
    assert {s["item_id"] for s in other} != {s["item_id"] for s in sample}


def test_topup_sheet_accepted_and_seeds_recorded(tmp_path):
    pool, spec, sample, base_sheet, base, top = _setup(tmp_path)
    sheet = _write(tmp_path / "union.tsv", base + top)
    _, res = ingest(
        [sheet],
        pool,
        CFG,
        0,
        dropped_reef_mode="informational",
        topup=TopupInput(base_sheet, SEED, spec, sample),
    )
    assert res["n"] == 16 and res["topup"]["seed"] == SEED
    assert res["topup"]["spec"]["n_kept"] == 4 and res["topup"]["n_topup"] == 6
    assert len(res["topup"]["base_sheet_sha256"]) == 64
    ctx = json.loads((pool / "pool-context.json").read_text())
    assert ctx["audits"][SRC]["topup"]["seed"] == SEED


def test_sheet_with_a_foreign_row_is_refused(tmp_path):
    pool, spec, sample, base_sheet, base, top = _setup(tmp_path)
    foreign = {
        "group": "kept",
        "item_id": f"{SRC}-024x",
        "source_id": SRC,
        "verdict": "reef",
        "reviewer": "T",
    }
    sheet = _write(tmp_path / "union.tsv", base + top + [foreign])
    with pytest.raises(AuditSheetError, match="unexpected"):
        ingest([sheet], pool, CFG, 0, topup=TopupInput(base_sheet, SEED, spec, sample))
    swapped = _write(tmp_path / "swap.tsv", base + top[:-1] + [foreign])
    with pytest.raises(AuditSheetError):
        ingest([swapped], pool, CFG, 0, topup=TopupInput(base_sheet, SEED, spec, sample))
    assert json.loads((pool / "pool-context.json").read_text())["audits"] == {}


def test_topup_too_large_for_new_rows_raises(tmp_path):
    pool = _fixture(tmp_path)[0]
    with pytest.raises(ValueError, match="new rows"):
        topup_sample(
            read_rows(pool),
            new_release_ids(tmp_path / "rel", "v2"),
            parse_spec(f"{SRC}=99:0"),
            SEED,
            image_resolver(pool, SRC, []),
        )


def test_recorded_candidates_make_the_sample_independent_of_files(tmp_path):
    pool, spec, sample, *_ = _setup(tmp_path)
    rows = read_rows(pool)
    lst = tmp_path / "cand.txt"
    write_candidates(lst, candidate_ids(rows, spec, image_resolver(pool, SRC, [])))
    for f in (pool / "images" / SRC).glob("*.jpg"):  # delete every image
        f.unlink()
    again = topup_sample(
        rows,
        new_release_ids(tmp_path / "rel", "v2"),
        spec,
        SEED,
        recorded_resolver(lst),
    )
    assert again == sample
    # without the recorded list the deleted images leave no candidates: the old behaviour
    with pytest.raises(ValueError):
        topup_sample(
            rows,
            new_release_ids(tmp_path / "rel", "v2"),
            spec,
            SEED,
            image_resolver(pool, SRC, []),
        )
