"""pretrain-pool export: schema, attribution, tier refusal, build -> gate. Offline."""

from __future__ import annotations

import hashlib
import io
import json

import numpy as np
import pyarrow.parquet as pq
import pytest
from PIL import Image

from marinedata.gates.pool_config import PoolConfig
from marinedata.pool_export import COLUMNS, PoolExportError, build_pool_config

SOURCES = ("a", "b", "c")
REGIONS = ("r1", "r2")


def _png(i: int) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (8 + i, 6), (i * 10 % 256, 3, 4)).save(buf, "PNG")
    return buf.getvalue()


def _make_pool(d, n: int = 20, **override):
    (d / "images").mkdir(parents=True)
    rows = []
    for i in range(n):
        data = _png(i)
        sha = hashlib.sha256(data).hexdigest()
        (d / "images" / f"{sha}.png").write_bytes(data)
        s = i % 3
        rows.append(
            {
                "image_sha256": sha,
                "dup_cluster_id": f"dc-{i}",
                "source_id": SOURCES[s],
                "region": REGIONS[i % 2],
                "license": "CC-BY-4.0",
                "license_url": "https://creativecommons.org/licenses/by/4.0/",
                "attribution": f"Creator {SOURCES[s]}",
                "creator": f"Creator {SOURCES[s]}",
                "title": f"Dataset {SOURCES[s]}",
                "doi": f"10.1234/{SOURCES[s]}",
                "upstream_url": f"https://media.example.org/{i}.png",
                "tier": "T1_PERMISSIVE",
                "license_verified_on": "2026-11-01",
                "tdm_signal": "none",
                "download_host": "media.example.org",
                "privacy_flag": "clear",
                "site_id": f"s{i}",
                "selected": True,
                "lat": 12.3456,
                "lon": 45.6789,
                "location_sensitive": i == 0,
                "curation_reasons": ["sharp", "reef"],
                **(override if i == 0 else {}),
            }
        )
    (d / "pool.jsonl").write_text("\n".join(json.dumps(r) for r in rows))
    (d / "plan.yaml").write_text("name: plan-t\nlabels: none\n")
    emb = np.random.default_rng(1).normal(size=(n, 16)).astype(np.float32)
    emb /= np.linalg.norm(emb, axis=1, keepdims=True)
    # eval embeddings orthogonal-ish: a distinct draw
    ev = np.random.default_rng(99).normal(size=(2, 16)).astype(np.float32)
    ev /= np.linalg.norm(ev, axis=1, keepdims=True)
    # rows sorted by sha in the gate? gate reads file order; embeddings follow file order
    np.save(d / "pool-emb.npy", emb)
    np.save(d / "eval-emb.npy", ev)
    (d / "pool-context.json").write_text(
        json.dumps(
            {
                "labelled": [
                    {
                        "image_sha256": "l1",
                        "split": "test",
                        "dup_cluster_id": "dc-l1",
                        "group_keys": ["site:z/1"],
                    },
                    {
                        "image_sha256": "l2",
                        "split": "train",
                        "dup_cluster_id": "dc-l2",
                        "group_keys": ["site:z/2"],
                    },
                ],
                "privacy_scanned": n,
                "dedup_run": {"ann_backend": "exact", "inputs_digest": "d1", "decon": True},
                "inputs_digest": "d1",
                "eval_ids": ["l1", "l2"],
            }
        )
    )
    (d / "harvest-policy.json").write_text(
        json.dumps(
            {
                "version": 1,
                "rows": [{"host": "media.example.org", "fetched_at": "t", "verdict": "allowed"}],
            }
        )
    )
    return rows


def _gate(args_dir, tmp_path) -> int:
    from marinedata.cli import build_parser

    # 2 regions cannot meet the default 35 % region cap: the fixture loosens it in yaml
    cfg = tmp_path / "pool.yaml"
    cfg.write_text("caps:\n  max_region_share: 0.6\n")
    args = build_parser().parse_args(
        [
            "release",
            "gate",
            "--pool",
            str(args_dir),
            "--gates",
            str(tmp_path / "G.json"),
            "--pool-config",
            str(cfg),
        ]
    )
    return args.func(args)


def _build(tmp_path, **kw):
    pool = tmp_path / "pool"
    _make_pool(pool, **kw)
    return pool, build_pool_config(pool, tmp_path / "out", PoolConfig(audit_min_source_rows=1000))


def test_schema_and_rows(tmp_path):
    _, res = _build(tmp_path)
    assert res.n_rows == 20 and len(res.shards) == 1
    t = pq.read_table(res.shards[0])
    assert t.column_names == [c for c, _ in COLUMNS]
    row = t.to_pylist()[0]
    assert row["image"]["bytes"] and row["width"] >= 8 and row["licence_tier"] == "T1_PERMISSIVE"
    assert row["image_sha256"] == hashlib.sha256(row["image"]["bytes"]).hexdigest()
    assert row["curation_reasons"] == "sharp; reef"
    assert b"huggingface" in t.schema.metadata


def test_location_generalised_only_when_sensitive_or_unflagged(tmp_path):
    _, res = _build(tmp_path)
    rows = {r["image_sha256"]: r for r in pq.read_table(res.shards[0]).to_pylist()}
    flags = sorted(r["location_generalised"] for r in rows.values())
    assert flags.count(True) == 1
    gen = next(r for r in rows.values() if r["location_generalised"])
    assert (gen["lat"], gen["lon"]) == (12.3, 45.7)


def test_attribution_non_null_and_no_source_row_duplicating_its_only_record(tmp_path):
    _, res = _build(tmp_path)
    t = pq.read_table(res.attribution).to_pylist()
    # each source has one DOI whose creator is the source's: the record row carries it, no twin
    assert len(t) == 3 and {r["kind"] for r in t} == {"record"}
    assert len({(r["source_id"], r["doi"]) for r in t}) == 3
    for r in t:
        assert r["creator"] and r["licence_id"] and r["licence_url"] and r["url"]
    assert "| a |" in (res.out_dir / "ATTRIBUTION.md").read_text()


def test_source_row_kept_when_it_names_a_different_creator_or_several_records(tmp_path):
    pool = tmp_path / "pool"
    rows = _make_pool(pool)
    lines = [json.loads(x) for x in (pool / "pool.jsonl").read_text().splitlines()]
    for r in lines:
        r["source_creator"], r["source_title"] = f"Org {r['source_id']}", "Collection"
        r["source_url"] = f"https://example.org/{r['source_id']}"
        if r["source_id"] == "a":  # a second DOI under source a
            r["doi"] = "10.1234/a2" if r["image_sha256"] > "8" else r["doi"]
    (pool / "pool.jsonl").write_text("\n".join(json.dumps(r) for r in lines))
    res = build_pool_config(pool, tmp_path / "out", PoolConfig(audit_min_source_rows=1000))
    t = pq.read_table(res.attribution).to_pylist()
    src = [r for r in t if r["kind"] == "source"]
    assert {r["source_id"] for r in src} >= {"b", "c"}  # creator differs from the record's
    assert all(r["creator"] == f"Org {r['source_id']}" for r in src)
    assert all(r["url"] == f"https://example.org/{r['source_id']}" for r in src)
    assert len(rows) == 20


def test_shards_land_once_under_data_pretrain_pool(tmp_path):
    _, res = _build(tmp_path)
    shard = res.shards[0]
    assert shard.parent == tmp_path / "out" / "data" / "pretrain-pool"
    assert shard.name == "train-00000-of-00001.parquet"
    assert not (tmp_path / "out" / "data" / "pretrain-pool" / "data").exists()
    assert json.loads((tmp_path / "out" / "POOL_EXPORT.json").read_text())["shards"] == [shard.name]


def test_gate_pool_writes_gates_json_under_release_dir_never_cwd(tmp_path, monkeypatch):
    from marinedata.cli import build_parser

    pool, _ = _build(tmp_path)
    cfg = tmp_path / "pool.yaml"
    cfg.write_text("caps:\n  max_region_share: 0.6\n")
    cwd = tmp_path / "cwd"
    cwd.mkdir()
    monkeypatch.chdir(cwd)
    rel = tmp_path / "rel" / "deep"
    argv = ["release", "gate", "--pool", str(pool), "--pool-config", str(cfg)]
    args = build_parser().parse_args([*argv, "--release-dir", str(rel)])
    assert args.func(args) == 0
    assert (rel / "GATES.json").is_file() and not (cwd / "GATES.json").exists()
    bare = build_parser().parse_args(argv)  # nowhere to write: refuse, do not fall back to cwd
    assert bare.func(bare) == 2 and not (cwd / "GATES.json").exists()


def test_missing_creator_raises(tmp_path):
    pool = tmp_path / "pool"
    _make_pool(pool, creator=None)
    with pytest.raises(PoolExportError, match="creator"):
        build_pool_config(pool, tmp_path / "out", PoolConfig())


def test_non_permissive_tier_raises(tmp_path):
    pool = tmp_path / "pool"
    _make_pool(pool, tier="T3_NONCOMMERCIAL")
    with pytest.raises(PoolExportError, match="D9"):
        build_pool_config(pool, tmp_path / "out", PoolConfig())
    assert not (tmp_path / "out").exists()


def test_skips_are_counted_not_silent(tmp_path):
    pool = tmp_path / "pool"
    _make_pool(pool, selected=False)
    res = build_pool_config(pool, tmp_path / "out", PoolConfig())
    assert res.n_rows == 19 and res.skipped == {"not-selected": 1}
    assert json.loads((tmp_path / "out" / "POOL_EXPORT.json").read_text())["skipped"]


def test_end_to_end_gate_passes_then_fails(tmp_path):
    pool, res = _build(tmp_path)
    assert res.n_rows == 20
    assert _gate(pool, tmp_path) == 0
    lines = (pool / "pool.jsonl").read_text().splitlines()
    first = json.loads(lines[0])
    first["license_url"] = None
    lines[0] = json.dumps(first)
    (pool / "pool.jsonl").write_text("\n".join(lines))
    assert _gate(pool, tmp_path) == 1


def test_cli_release_build_configs(tmp_path):
    from marinedata.cli import build_parser

    pool = tmp_path / "pool"
    _make_pool(pool)
    args = build_parser().parse_args(
        [
            "release",
            "build",
            "--release",
            "r1",
            "--configs",
            "pretrain-pool",
            "--pool-dir",
            str(pool),
            "--out",
            str(tmp_path / "o"),
        ]
    )
    assert args.func(args) == 0
    assert (tmp_path / "o/releases/r1/pretrain-pool/ATTRIBUTION.parquet").is_file()


def test_cli_release_build_without_configs_needs_split_map(tmp_path):
    from marinedata.cli import build_parser

    args = build_parser().parse_args(
        ["release", "build", "--release", "r1", "--out", str(tmp_path / "o")]
    )
    assert args.func(args) == 2


def test_card_section_is_rendered_from_attribution_parquet(tmp_path):
    pool = tmp_path / "pool"
    _make_pool(pool)
    out = tmp_path / "o"
    from marinedata.pool_export import build_pool_config, card_section

    build_pool_config(pool, out)
    text = (out / "CARD_SECTION.md").read_text()
    assert text.startswith("## Attribution (pretrain-pool)")
    attribution = card_section(out / "ATTRIBUTION.parquet")
    assert text.startswith(attribution)
    assert (out / "ATTRIBUTION.md").read_text() in text
    qc = text[len(attribution) :]
    assert "## Curation and QC (pretrain-pool)" in qc
    assert "**P5 rubric.**" in qc and "SSCD near-duplicate removal" in qc
    assert "yohan" not in text.lower()
