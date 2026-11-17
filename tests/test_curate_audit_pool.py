"""curate audit --html / audit-ingest and the P5 read side (no network, tiny synthetic images)."""

from __future__ import annotations

import csv
import json
import re
from dataclasses import replace
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from PIL import Image

from marinedata.curate.audit_html import write_review_pages
from marinedata.curate.audit_ingest import AuditSheetError, ingest
from marinedata.curate.audit_pool import REVIEW_COLUMNS, SHEET_COLUMNS, audit_sample
from marinedata.curate.cli import add_curate_subparser
from marinedata.gates.pool import PoolInputs, run_pool_gate
from marinedata.gates.pool_audit import audit_failure, sheet_hashes
from marinedata.gates.pool_config import PoolConfig, load_pool_config
from marinedata.gates.pool_load import load_inputs, read_rows

CFG = PoolConfig(
    audit_min_source_rows=10,
    audit_kept_share=0.5,
    audit_sample_min=10,
    audit_sample_max=10,
    audit_dropped_n=5,
    audit_thumb_px=64,
)
SEED = 3


def _pool(tmp: Path, n_kept: int = 20, n_dropped: int = 8, source: str = "src-a") -> Path:
    rows = []
    for i in range(n_kept + n_dropped):
        sha = f"{source}-{i:04d}"
        rel = f"images/{source}/{sha}.jpg"
        (tmp / rel).parent.mkdir(parents=True, exist_ok=True)
        Image.new("RGB", (900, 600), (i * 7 % 255, 90, 120)).save(tmp / rel)
        rows.append(
            {
                "image_sha256": sha,
                "source_id": source,
                "region": "R",
                "image_path": rel,
                "excluded_reason": None if i < n_kept else "cascade:blurry",
                "split_group": "g",
            }
        )
    pq.write_table(pa.Table.from_pylist(rows), tmp / "pool.parquet")
    (tmp / "pool-context.json").write_text(json.dumps({"audits": {}}))
    return tmp


def _fill(tmp: Path, pool: Path, out: Path, kept: str = "reef", dropped: str = "non-reef") -> Path:
    sample = audit_sample(pool, read_rows(pool), "src-a", CFG, SEED)
    with out.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=SHEET_COLUMNS, delimiter="\t")
        w.writeheader()
        for s in sample:
            verdict = kept if s["group"] == "kept" else dropped
            w.writerow(
                {**s, "group": "", "excluded_reason": "", "verdict": verdict, "reviewer": "T"}
            )
    return out


def test_sample_sizes_and_determinism(tmp_path):
    pool = _pool(tmp_path)
    a = audit_sample(pool, read_rows(pool), "src-a", CFG, SEED)
    assert a == audit_sample(pool, read_rows(pool), "src-a", CFG, SEED)
    assert [s["group"] for s in a].count("kept") == 10
    assert [s["group"] for s in a].count("dropped") == 5


def test_blind_page_has_no_group_labels_and_is_self_contained(tmp_path):
    pool = _pool(tmp_path)
    sample = audit_sample(pool, read_rows(pool), "src-a", CFG, SEED)
    [(path, size, count)] = write_review_pages(
        pool, sample, "src-a", tmp_path / "o", CFG, SEED, True
    )
    html = path.read_text()
    assert count == 15 and size == path.stat().st_size
    low = re.sub(r"data:image/jpeg;base64,[A-Za-z0-9+/=]+", "", html).lower()
    for sealed in ("excluded_reason", '"group"', "cascade", "retained"):
        assert sealed not in low
    ids = [m for m in re.findall(r'"id":"([^"]+)"', html)]
    assert ids != sorted(ids, key=lambda i: int(i.rsplit("-", 1)[1]))  # not in kept-first order
    assert "kept" not in low and "dropped" not in low and "blurry" not in low
    assert "TRIAL" in html and "http://" not in html and "https://" not in html
    assert "<script src" not in html and "localStorage" in html and "catch" in html


def test_blind_export_without_sealed_columns_ingests_same_verdicts(tmp_path):
    pool = _pool(tmp_path)
    full = _fill(tmp_path, pool, tmp_path / "full.tsv")
    blind = tmp_path / "blind.tsv"
    keep = REVIEW_COLUMNS
    with full.open() as fh, blind.open("w", newline="") as out:
        w = csv.DictWriter(out, fieldnames=keep, delimiter="\t", extrasaction="ignore")
        w.writeheader()
        w.writerows(csv.DictReader(fh, delimiter="\t"))
    _, a = ingest([full], pool, CFG, SEED)
    _, b = ingest([blind], pool, CFG, SEED)
    skip = {"ingested_at", "original_sheet_sha256"}
    assert {k: v for k, v in a.items() if k not in skip} == {
        k: v for k, v in b.items() if k not in skip
    }


def test_page_splits_above_size_limit(tmp_path):
    pool = _pool(tmp_path)
    sample = audit_sample(pool, read_rows(pool), "src-a", CFG, SEED)
    tiny = replace(CFG, audit_max_file_mb=0)  # every image overflows -> one image per part
    parts = write_review_pages(pool, sample, "src-a", tmp_path / "o", tiny, SEED, False)
    assert len(parts) == 15 and "part1of15" in parts[0][0].name


def test_ingest_pass_then_p5_pass_only_with_audit(tmp_path):
    pool = _pool(tmp_path)
    src, res = ingest([_fill(tmp_path, pool, tmp_path / "s.tsv")], pool, CFG, SEED)
    assert res["verdict"] == "PASS" and res["precision"] == 1.0 and res["dropped_reef"] == 0.0
    assert res["reviewer"] == "maintainer" and len(res["sheet_sha256"]) == 64
    ctx = json.loads((pool / "pool-context.json").read_text())
    assert ctx["audits"][src]["sheet_sha256"] == res["sheet_sha256"]
    rows = read_rows(pool)
    kept = [r for r in rows if not r["excluded_reason"]]
    inp = load_inputs(pool)
    assert inp.audit_sheets == sheet_hashes(pool, ctx["audits"])
    gate = run_pool_gate(rows, inp, CFG)
    assert not [line for line in gate.failures if line.startswith("P5")], gate.failures
    assert gate.counts["verdict:P5"] == "PASS" and len(kept) == 20
    # without the audit: P5 fails (source has 20 >= 10 retained rows)
    bare = run_pool_gate(rows, PoolInputs(), CFG)
    assert bare.counts["verdict:P5"] == "FAIL"


def test_failures_precision_dropped_reef_unsure(tmp_path):
    pool = _pool(tmp_path)
    s = _fill(tmp_path, pool, tmp_path / "s.tsv", kept="non-reef")
    _, res = ingest([s], pool, CFG, SEED)
    assert res["verdict"] == "FAIL" and "kept-precision" in res["reason"]
    s = _fill(tmp_path, pool, tmp_path / "s2.tsv", dropped="reef")
    _, res = ingest([s], pool, CFG, SEED)
    assert res["verdict"] == "FAIL" and "dropped-reef" in res["reason"]
    s = _fill(tmp_path, pool, tmp_path / "s3.tsv", kept="unsure")
    _, res = ingest([s], pool, CFG, SEED)
    assert res["verdict"] == "FAIL" and "unsure 10/15" in res["reason"] and res["unsure"] == 10


def test_unsure_is_excluded_from_rates_and_reported(tmp_path):
    pool = _pool(tmp_path)
    s = _fill(tmp_path, pool, tmp_path / "s.tsv")
    lines = s.read_text().splitlines()
    cols = lines[0].split("\t")
    v = cols.index("verdict")
    row = lines[1].split("\t")
    row[v] = "unsure"  # 1 of 15 unsure (6.7 % <= 10 %)
    lines[1] = "\t".join(row)
    s.write_text("\n".join(lines) + "\n")
    _, res = ingest([s], pool, CFG, SEED)
    assert res["unsure"] == 1 and res["verdict"] == "PASS" and res["n"] == 15


def test_partial_and_wrong_sheets_refused(tmp_path):
    pool = _pool(tmp_path)
    s = _fill(tmp_path, pool, tmp_path / "s.tsv")
    text = s.read_text()
    lines = text.splitlines()
    cols = lines[0].split("\t")
    row = lines[3].split("\t")
    row[cols.index("verdict")] = ""
    partial = tmp_path / "p.tsv"
    partial.write_text("\n".join([*lines[:3], "\t".join(row), *lines[4:]]) + "\n")
    with pytest.raises(AuditSheetError, match="partial sheet: 1 of 15"):
        ingest([partial], pool, CFG, SEED)
    wrong = tmp_path / "w.tsv"
    first = lines[1].split("\t")[1]
    wrong.write_text(text.replace(first, "src-a-9999"))
    with pytest.raises(AuditSheetError, match="do not match the seeded sample"):
        ingest([wrong], pool, CFG, SEED)
    with pytest.raises(AuditSheetError, match="do not match the seeded sample"):
        ingest([s], pool, CFG, SEED + 1)
    bad = tmp_path / "b.tsv"
    bad.write_text(text.replace("non-reef", "maybe"))
    with pytest.raises(AuditSheetError, match="verdicts must be one of"):
        ingest([bad], pool, CFG, SEED)
    assert json.loads((pool / "pool-context.json").read_text())["audits"] == {}


def test_tampered_stored_sheet_refused_at_gate_time(tmp_path):
    pool = _pool(tmp_path)
    src, _ = ingest([_fill(tmp_path, pool, tmp_path / "s.tsv")], pool, CFG, SEED)
    stored = pool / "audits" / f"{src}.tsv"
    stored.write_text(stored.read_text().replace("non-reef", "reef"))
    inp = load_inputs(pool)
    gate = run_pool_gate(read_rows(pool), inp, CFG)
    assert gate.counts["verdict:P5"] == "FAIL" and gate.counts["failed:P5"] == 1
    assert "tampered" in audit_failure(inp.audits[src], inp.audit_sheets[src])
    stored.unlink()
    inp = load_inputs(pool)
    assert inp.audit_sheets == {}
    assert "missing" in audit_failure(inp.audits[src], None)
    assert run_pool_gate(read_rows(pool), inp, CFG).counts["failed:P5"] == 1


def test_pool_yaml_audit_keys_load():
    cfg = load_pool_config()
    assert cfg.audit_min_precision == 0.95 and cfg.audit_max_dropped_reef == 0.10
    assert (cfg.audit_sample_min, cfg.audit_sample_max, cfg.audit_dropped_n) == (200, 1000, 200)


def test_cli_registers_html_and_ingest():
    import argparse

    p = argparse.ArgumentParser()
    add_curate_subparser(p.add_subparsers())
    a = p.parse_args(["curate", "audit", "--html", "--pool-dir", "x", "--out-dir", "y"])
    assert a.html and a.pool_dir == Path("x")
    assert p.parse_args(["curate", "audit-ingest", "a.tsv", "--pool-dir", "x"]).tsv == [
        Path("a.tsv")
    ]


def test_dropped_reef_ignores_dup_and_cap_drops():
    from marinedata.curate.audit_ingest import score

    rows = [
        {"item_id": "k", "verdict": "reef"},
        {"item_id": "d1", "verdict": "reef"},  # dup drop: not a content judgement
        {"item_id": "d2", "verdict": "reef"},  # cap drop
        {"item_id": "d3", "verdict": "non-reef"},  # content drop, correctly dropped
    ]
    groups = {"k": "kept", "d1": "dropped", "d2": "dropped", "d3": "dropped"}
    why = {"k": "", "d1": "dup:dc-1", "d2": "cap_region", "d3": "cascade:blurry"}
    res = score(rows, groups, CFG, why)
    assert res["dropped_reef"] == 0.0 and res["n_dropped_decided"] == 1
    assert res["n_dropped_non_content_ignored"] == 2 and res["verdict"] == "PASS"
    # without reasons every dropped row counts (old behaviour)
    assert score(rows, groups, CFG)["dropped_reef"] == 2 / 3
    # a sample with no content drop at all: nothing to judge, not a failure
    only_dup = score(rows[:2], groups, CFG, why)
    assert only_dup["dropped_reef"] is None and "no decided dropped" not in only_dup["reason"]


def test_privacy_drops_not_scored_but_reported():
    from marinedata.curate.audit_ingest import score

    rows = [
        {"item_id": "k", "verdict": "reef"},
        {"item_id": "p1", "verdict": "reef"},  # face drop: intentional, whatever the image shows
        {"item_id": "c1", "verdict": "non-reef"},
    ]
    groups = {"k": "kept", "p1": "dropped", "c1": "dropped"}
    why = {"k": "", "p1": "privacy_face", "c1": "cascade:blurry"}
    res = score(rows, groups, CFG, why)
    assert res["dropped_reef"] == 0.0 and res["n_dropped_decided"] == 1
    assert res["n_privacy_drops_not_scored"] == 1 and res["privacy_drops_reef"] == 1
    assert res["verdict"] == "PASS"


def _p5_sample(kept_verdict="reef", n_kept=20, dropped_verdict="reef", n_dropped=5):
    rows = [{"item_id": f"k{i}", "verdict": kept_verdict} for i in range(n_kept)]
    rows += [{"item_id": f"d{i}", "verdict": dropped_verdict} for i in range(n_dropped)]
    groups = {r["item_id"]: ("kept" if r["item_id"][0] == "k" else "dropped") for r in rows}
    why = {r["item_id"]: ("" if groups[r["item_id"]] == "kept" else "low_visibility") for r in rows}
    return rows, groups, why


def test_p5_informational_dropped_reef_passes_but_gating_fails():
    from marinedata.curate.audit_ingest import score

    rows, groups, why = _p5_sample()
    gating = score(rows, groups, CFG, why)
    assert gating["dropped_reef"] == 1.0 and gating["verdict"] == "FAIL"
    assert gating["dropped_reef_mode"] == "gating"
    info = score(rows, groups, CFG, why, "informational")
    assert info["dropped_reef"] == 1.0 and info["dropped_reef_mode"] == "informational"
    assert info["verdict"] == "PASS" and info["reason"] == ""


def test_p5_informational_still_fails_hard_numbers():
    from marinedata.curate.audit_ingest import score

    rows, groups, why = _p5_sample(kept_verdict="non-reef")
    res = score(rows, groups, CFG, why, "informational")
    assert res["verdict"] == "FAIL" and "kept-precision" in res["reason"]
    rows, groups, why = _p5_sample(kept_verdict="unsure")
    res = score(rows, groups, CFG, why, "informational")
    assert res["verdict"] == "FAIL" and "unsure" in res["reason"]
    with pytest.raises(ValueError):
        score(rows, groups, CFG, why, "lenient")


def test_p5_gate_lists_per_source_entry_with_mode():
    from marinedata.curate.audit_ingest import score

    rows, groups, why = _p5_sample()
    rec = {**score(rows, groups, CFG, why, "informational"), "sheet_sha256": "x"}
    gate_rows = [
        {"image_sha256": f"s{i}", "source_id": "src-a", "region": "R", "excluded_reason": None}
        for i in range(12)
    ]
    res = run_pool_gate(
        gate_rows, PoolInputs(audits={"src-a": rec}, audit_sheets={"src-a": "x"}), CFG
    )
    entry = res.counts["p5:src-a"]
    assert entry["dropped_reef_mode"] == "informational" and entry["dropped_reef"] == 1.0
    assert entry["verdict"] == "PASS"
    assert not any(line.startswith("P5") for line in res.failures)


def test_ingest_records_maintainer_not_the_reviewer_name(tmp_path):
    pool = _pool(tmp_path)
    full = _fill(tmp_path, pool, tmp_path / "full.tsv")
    source, res = ingest([full], pool, CFG, SEED)
    assert res["reviewer"] == "maintainer" and len(res["original_sheet_sha256"]) == 1
    stored = (pool / "audits" / f"{source}.tsv").read_text()
    assert "\tT\t" not in stored and "\tmaintainer\t" in stored


def test_cli_dropped_reef_mode_flag(tmp_path, monkeypatch):
    import argparse

    p = argparse.ArgumentParser()
    add_curate_subparser(p.add_subparsers())
    base = ["curate", "audit-ingest", "a.tsv", "--pool-dir", "x"]
    assert p.parse_args(base).dropped_reef_mode == "gating"
    assert p.parse_args([*base, "--dropped-reef-mode", "informational"]).dropped_reef_mode == (
        "informational"
    )
    with pytest.raises(SystemExit):
        p.parse_args([*base, "--dropped-reef-mode", "nope"])


@pytest.mark.parametrize(("mode", "code"), [("gating", 1), ("informational", 0)])
def test_cli_audit_ingest_dropped_reef_mode_end_to_end(tmp_path, monkeypatch, mode, code):
    import argparse

    monkeypatch.setattr("marinedata.gates.pool_config.load_pool_config", lambda _p=None: CFG)
    pool = _pool(tmp_path)
    sheet = _fill(tmp_path, pool, tmp_path / "s.tsv", dropped="reef")
    p = argparse.ArgumentParser()
    add_curate_subparser(p.add_subparsers())
    args = p.parse_args(
        [
            *["curate", "audit-ingest", str(sheet), "--pool-dir", str(pool)],
            *["--seed", str(SEED), "--dropped-reef-mode", mode],
        ]
    )
    assert args.func(args) == code
    ctx = json.loads((pool / "pool-context.json").read_text())
    assert ctx["audits"]["src-a"]["dropped_reef_mode"] == mode
