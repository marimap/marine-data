"""Allotments (v1.5.0 interim builds), pinned select-pool wiring, tranche merge."""

from __future__ import annotations

import hashlib

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from marinedata.gates.pool_caps import retained
from marinedata.gates.pool_config import PoolConfig
from marinedata.pool_allot import ALLOT_SOURCE, apply_allotments, project_allotments
from marinedata.pool_tranche import merge_pool, retention


def _row(src: str, region: str, i: int, why: str | None = None) -> dict:
    return {
        "image_sha256": hashlib.sha256(f"{src}{i}".encode()).hexdigest(),
        "id": f"{src}-{i}",
        "source_id": src,
        "region": region,
        "excluded_reason": why,
    }


def _pinned() -> list[dict]:
    return [
        *(_row("a", "R1", i) for i in range(30)),
        *(_row("b", "R2", i) for i in range(30)),
        *(_row("c", "R3", i) for i in range(20)),
        *(_row("e", "R4", i) for i in range(20)),
    ]


def test_projection_binds_and_never_goes_below_pinned():
    doc = project_allotments(_pinned(), {("a", "R1"): 100, ("d", "R4"): 20}, PoolConfig())
    a = doc["source"]["a"]
    assert a["binding"] and a["pinned"] == 30 and a["allotted"] >= 40
    assert a["allotted"] <= 0.4 * doc["projected_total"] + 1
    assert doc["source"]["b"]["allotted"] >= doc["source"]["b"]["pinned"]
    assert doc["region"]["R1"]["allotted"] <= 0.35 * doc["projected_total"] + 1


def test_tranche_order_does_not_decide_a_binding_cap():
    pins = _pinned()
    doc = project_allotments(pins, {("a", "R1"): 100, ("d", "R4"): 60}, PoolConfig())
    pin = {r["image_sha256"] for r in pins}
    a_new = [_row("a", "R1", i) for i in range(100, 200)]
    d_new = [_row("d", "R4", i) for i in range(60)]
    first = apply_allotments([*pins, *a_new], doc, pin)  # tranche a alone
    kept_a = sum(1 for r in first if r["source_id"] == "a" and retained(r))
    assert kept_a == doc["source"]["a"]["allotted"]
    assert any(r["excluded_reason"] == ALLOT_SOURCE for r in first)
    both = apply_allotments([*pins, *d_new, *a_new], doc, pin)  # d first: a still gets its share
    assert sum(1 for r in both if r["source_id"] == "a" and retained(r)) == kept_a
    assert (
        sum(1 for r in both if r["source_id"] == "d" and retained(r))
        == doc["source"]["d"]["allotted"]
    )
    assert all(retained(r) for r in both if r["image_sha256"] in pin)


def _write_pool(d, rows):
    d.mkdir(parents=True)
    typed = {"excluded_reason": pa.string(), "image_path": pa.string()}
    cols = {k: pa.array([r.get(k) for r in rows], typed.get(k)) for k in rows[0]}
    pq.write_table(pa.table(cols), d / "pool.parquet")
    np.save(d / "pool-emb.npy", np.ones((len(rows), 4), np.float32))


def test_merge_pool_pins_base_and_keeps_images_of_trimmed_rows(tmp_path):
    base, tr = tmp_path / "base", tmp_path / "w2"
    base_rows = [{**r, "image_path": f"images/{r['source_id']}/x.jpg"} for r in _pinned()]
    _write_pool(base, base_rows)
    (base / "images").mkdir()
    (base / "eval-emb.npy").write_bytes(b"")
    (base / "pool-context.json").write_text('{"dedup_run": {}}')
    pq.write_table(
        pa.table({"image_sha256": [r["image_sha256"] for r in base_rows]}), base / "privacy.parquet"
    )
    new = [{**_row("a", "R1", i), "image_path": f"images/a/{i}.jpg"} for i in range(100, 200)]
    _write_pool(tr, new)
    (tr / "images").mkdir()
    pq.write_table(
        pa.table({"image_sha256": [r["image_sha256"] for r in new]}), tr / "privacy.parquet"
    )
    out = tmp_path / "out"
    s = merge_pool(base, [("w2", tr)], out, expect=[("d", 40, 1.0)], cfg=PoolConfig())
    got = pq.read_table(out / "pool.parquet").to_pylist()
    assert (
        sum(retained(r) for r in got if r["image_sha256"] in {b["image_sha256"] for b in base_rows})
        == 100
    )
    assert 0 < s["new_kept"] < 100 and "allotment_source" in s["new_by_reason"]
    assert all(r["image_path"].startswith("images/w2/") for r in got[100:])
    assert len(np.load(out / "pool-emb.npy")) == 200 and (out / "allotments.json").is_file()
    assert (out / "images" / "w2").is_symlink()


def test_retention_is_kept_over_fetched():
    rows = [
        {"status": "fetched", "excluded_reason": w} for w in (None, None, "dup:x", "cascade:blurry")
    ]
    assert retention(rows)["retention"] == 0.5


def test_prune_deletes_only_files_whose_bytes_are_in_the_shard(tmp_path):
    from marinedata.pool_tranche import prune_exported_images

    pool, tr, shards = tmp_path / "pool", tmp_path / "w2", tmp_path / "shards"
    (tr / "images/a").mkdir(parents=True)
    same, other, unsel = b"same-bytes", b"disk-bytes", b"unselected"
    for name, data in (("1.jpg", same), ("2.jpg", other), ("3.jpg", unsel)):
        (tr / "images/a" / name).write_bytes(data)
    rows = [{**_row("a", "R1", i), "image_path": f"images/w2/a/{i + 1}.jpg"} for i in range(3)]
    rows[2]["excluded_reason"] = "allotment_source"
    pool.mkdir()
    pq.write_table(
        pa.table({k: pa.array([r[k] for r in rows], pa.string()) for k in rows[0]}),
        pool / "pool.parquet",
    )
    shards.mkdir()
    img = pa.array(
        [{"bytes": same, "path": None}, {"bytes": b"other", "path": None}],
        pa.struct([("bytes", pa.binary()), ("path", pa.string())]),
    )
    shas = pa.array([rows[0]["image_sha256"], rows[1]["image_sha256"]])
    pq.write_table(pa.table({"image_sha256": shas, "image": img}), shards / "s.parquet")
    got = prune_exported_images(pool, [("w2", tr)], shards)
    assert got == {"deleted": 1, "kept_mismatch_or_missing": 1}
    assert not (tr / "images/a/1.jpg").exists()
    assert (tr / "images/a/2.jpg").exists() and (tr / "images/a/3.jpg").exists()


def test_prune_skips_tables_without_an_image_column_and_keeps_unverified_files(tmp_path):
    from marinedata.pool_tranche import prune_exported_images

    pool, tr, shards = tmp_path / "pool", tmp_path / "w2", tmp_path / "shards"
    (tr / "images/a").mkdir(parents=True)
    (tr / "images/a/1.jpg").write_bytes(b"x")
    row = {**_row("a", "R1", 0), "image_path": "images/w2/a/1.jpg"}
    pool.mkdir()
    pq.write_table(
        pa.table({k: pa.array([v], pa.string()) for k, v in row.items()}), pool / "pool.parquet"
    )
    (shards / "sources").mkdir(parents=True)  # data/sources/*.parquet: no pixels
    pq.write_table(
        pa.table({"image_sha256": [row["image_sha256"]], "source_id": ["a"]}),
        shards / "sources" / "t.parquet",
    )
    got = prune_exported_images(pool, [("w2", tr)], shards)
    assert got == {"deleted": 0, "kept_mismatch_or_missing": 0}
    assert (tr / "images/a/1.jpg").exists()
