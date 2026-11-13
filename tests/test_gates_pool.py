"""Pretrain-pool gate (P1-P8), apply_caps, the bridge rule and the pool CLI. Offline."""

from __future__ import annotations

import json

import numpy as np
import pytest

from marinedata.dedup.confirm import ConfirmRules
from marinedata.dedup.groups import GroupRecord, bridge_groups, pool_keys
from marinedata.gates import POOL, V11_REQUIRED
from marinedata.gates.pool import PoolInputs, run_pool_gate
from marinedata.gates.pool_caps import PoolCapError, apply_caps
from marinedata.gates.pool_config import PoolConfig, PoolConfigError, load_pool_config

CFG = PoolConfig(audit_min_source_rows=1000)
SOURCES = ("a", "b", "c")
REGIONS = ("r1", "r2", "r3")


def _row(i: int, **kw):
    base = {
        "image_sha256": f"p{i:04d}",
        "dup_cluster_id": f"dc-p{i:04d}",
        "source_id": SOURCES[i % 3],
        "region": REGIONS[i % 3],
        "license": "CC-BY-4.0",
        "license_url": "https://creativecommons.org/licenses/by/4.0/",
        "attribution": "someone",
        "tier": "T1_PERMISSIVE",
        "license_verified_on": "2026-11-01",
        "tdm_signal": "none",
        "download_host": "media.example.org",
        "privacy_flag": "clear",
        "site_id": f"s{i}",
    }
    return {**base, **kw}


def _rows(n: int = 12):
    return [_row(i) for i in range(n)]


def _emb(n: int, seed: int):
    v = np.random.default_rng(seed).normal(size=(n, 16)).astype(np.float32)
    return v / np.linalg.norm(v, axis=1, keepdims=True)


def _ok_audits() -> dict:
    return {s: {"verdict": "PASS", "sheet_sha256": f"h-{s}"} for s in SOURCES}


def _inputs(rows, **kw) -> PoolInputs:
    base = {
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
        "policy": {"media.example.org": "allowed"},
        "audits": {},
        "audit_sheets": {s: f"h-{s}" for s in SOURCES},
        "privacy_scanned": len(rows),
        "dedup_run": {"ann_backend": "ivf", "inputs_digest": "d1", "decon": True},
        "inputs_digest": "d1",
        "pool_emb": _emb(len(rows), 1),
        "eval_emb": _emb(5, 2),
        "eval_ids": [f"e{i}" for i in range(5)],
    }
    return PoolInputs(**{**base, **kw})


def _codes(result) -> set[str]:
    return {line.split(":")[0] for line in result.failures}


def test_all_pass_fixture():
    rows = _rows()
    result = run_pool_gate(rows, _inputs(rows), CFG)
    assert result.passed, result.failures
    assert result.counts["ann_backend:ivf"] == 1
    assert result.counts["retained"] == 12


def _fail(code: str, rows, inp: PoolInputs | None = None, cfg: PoolConfig = CFG):
    result = run_pool_gate(rows, inp or _inputs(rows), cfg)
    assert not result.passed
    assert code in _codes(result), result.failures
    return result


@pytest.mark.parametrize(
    "col", ["license", "license_url", "attribution", "tier", "license_verified_on"]
)
def test_p1_null_licence_field_fails(col):
    rows = _rows()
    rows[0] = {**rows[0], col: None}
    _fail("P1", rows)


def test_p1_tier_outside_t0_t1_fails():
    rows = _rows()
    rows[0] = {**rows[0], "tier": "T2_COPYLEFT"}
    _fail("P1", rows)


def test_p2_tdm_signal_reserved_fails():
    rows = _rows()
    rows[0] = {**rows[0], "tdm_signal": "reserved"}
    _fail("P2", rows)


def test_p2_host_without_policy_row_fails():
    rows = _rows()
    rows[0] = {**rows[0], "download_host": "nopolicy.example.org"}
    assert "no harvest policy row" in _fail("P2", rows).failures[0]


def test_p2_d8_reserved_host_fails_even_for_cc_row():
    rows = _rows()
    _fail("P2", rows, _inputs(rows, policy={"media.example.org": "reserved"}))


def test_p3_pool_sha_in_labelled_eval_fails():
    rows = _rows()
    rows[1] = {**rows[1], "image_sha256": "l1"}
    _fail("P3", rows)


def test_p3_pool_dup_cluster_in_eval_group_fails():
    rows = _rows()
    rows[1] = {**rows[1], "dup_cluster_id": "dc-l1"}
    _fail("P3", rows)


def test_p3_without_labelled_map_fails_not_skips():
    rows = _rows()
    _fail("P3", rows, _inputs(rows, labelled=[]))


def test_p3_train_group_is_not_an_eval_home():
    rows = _rows()
    rows[1] = {**rows[1], "dup_cluster_id": "dc-l2"}
    assert run_pool_gate(rows, _inputs(rows), CFG).passed


def test_p4_group_key_equal_to_eval_key_fails():
    rows = _rows()
    rows[2] = {**rows[2], "group_keys": ["site:z/1"]}
    _fail("P4", rows)


def test_p5_big_source_without_audit_fails_then_passes_with_audit():
    rows = _rows()
    cfg = PoolConfig(audit_min_source_rows=4)
    _fail("P5", rows, cfg=cfg)
    assert run_pool_gate(rows, _inputs(rows, audits=_ok_audits()), cfg).passed
    _fail(
        "P5",
        rows,
        _inputs(rows, audits={**_ok_audits(), "a": {"verdict": "FAIL", "reason": "x"}}),
        cfg,
    )


def test_p5_below_threshold_is_not_applicable_not_pass():
    rows = _rows()
    result = run_pool_gate(rows, _inputs(rows), PoolConfig(audit_min_source_rows=10_000))
    assert result.counts["verdict:P5"] == "not_applicable"
    assert "per-source rows" in result.counts["not_applicable:P5"]
    assert result.counts["checks_not_applicable"] == 1
    assert result.counts["checks_passed"] == 7


def test_p5_above_threshold_verdicts():
    rows = _rows()
    cfg = PoolConfig(audit_min_source_rows=4)
    assert _fail("P5", rows, cfg=cfg).counts["verdict:P5"] == "FAIL"
    ok = run_pool_gate(rows, _inputs(rows, audits=_ok_audits()), cfg)
    assert ok.counts["verdict:P5"] == "PASS"
    assert ok.counts["checks_passed"] == 8


def test_p6_incomplete_privacy_scan_fails():
    rows = _rows()
    _fail("P6", rows, _inputs(rows, privacy_scanned=len(rows) - 1))


def test_p6_face_identifiable_fails():
    rows = _rows()
    rows[0] = {**rows[0], "privacy_flag": "face_identifiable"}
    _fail("P6", rows)


def test_p7_stale_inputs_digest_fails():
    rows = _rows()
    _fail("P7", rows, _inputs(rows, inputs_digest="other"))


def test_p7_no_dedup_run_or_bad_backend_fails():
    rows = _rows()
    _fail("P7", rows, _inputs(rows, dedup_run=None))
    _fail(
        "P7",
        rows,
        _inputs(rows, dedup_run={"ann_backend": "magic", "inputs_digest": "d1", "decon": True}),
    )


def test_p7_decon_not_run_fails():
    rows = _rows()
    _fail("P7", rows, _inputs(rows, eval_emb=None))


def test_decon_flag_without_excluded_reason_fails_and_with_reason_passes():
    rows = _rows(30)
    pool_emb = _emb(len(rows), 1)
    eval_emb = np.vstack([_emb(4, 2), pool_emb[3:4]])  # eval image identical to pool row 3
    inp = _inputs(rows, pool_emb=pool_emb, eval_emb=eval_emb, eval_ids=list("abcde"))
    result = _fail("P7", rows, inp)
    assert "p0003" in result.failures[0] and result.counts["decon_flagged_pairs"] >= 1
    rows[3] = {**rows[3], "excluded_reason": "decon: near-duplicate of eval e"}
    assert run_pool_gate(rows, inp, CFG).passed


def test_p8_source_over_cap_fails():
    rows = [_row(i, source_id="a" if i < 6 else SOURCES[1 + i % 2]) for i in range(12)]
    assert "source a" in _fail("P8", rows).failures[0]


def test_p8_region_over_cap_and_null_region_fail():
    rows = [_row(i, region="r1" if i < 6 else "r2") for i in range(12)]
    _fail("P8", rows)
    rows = _rows()
    rows[0] = {**rows[0], "region": None}
    _fail("P8", rows)


def test_excluded_rows_leave_the_pool_but_need_no_other_assertion():
    rows = _rows(30)
    rows[0] = {**rows[0], "license": None, "excluded_reason": "cap_source"}
    result = run_pool_gate(rows, _inputs(rows), CFG)
    assert result.passed and result.counts["excluded:cap_source"] == 1


# --------------------------------------------------------------------- apply_caps


def _skewed(n: int = 200):
    out = []
    for i in range(n):
        src = "big" if i % 10 < 7 else f"s{i % 4}"
        reg = "r0" if (i // 10) % 10 >= 4 else f"r{1 + i % 4}"
        out.append(_row(i, source_id=src, region=reg))
    return out


def test_apply_caps_deterministic_and_gate_passes():
    cfg = PoolConfig()
    rows = _skewed()
    a, b = apply_caps(rows, cfg), apply_caps(list(reversed(rows)), cfg)
    key = lambda out: sorted((r["image_sha256"], r.get("excluded_reason")) for r in out)  # noqa: E731
    assert key(a) == key(b)
    assert all("excluded_reason" not in r for r in rows)  # input untouched
    reasons = {r.get("excluded_reason") for r in a}
    assert {"cap_source", "cap_region"} <= reasons
    inp = _inputs(a, pool_emb=_emb(len(a), 1))
    assert run_pool_gate(a, inp, cfg).passed
    assert apply_caps(a, cfg) == a  # idempotent
    assert key(apply_caps(rows, cfg.__class__.from_dict({"caps": {"seed": 7}}))) != key(a)


def test_apply_caps_rejects_infeasible_and_null_region():
    two = [_row(i, source_id=("a", "b")[i % 2], region=REGIONS[i % 3]) for i in range(10)]
    with pytest.raises(PoolCapError):
        apply_caps(two, PoolConfig())
    rows = _rows()
    rows[0] = {**rows[0], "region": None}
    with pytest.raises(PoolCapError):
        apply_caps(rows, PoolConfig())


# --------------------------------------------------------------------- bridge


def test_bridge_never_merges_labelled_groups_and_withholds_pool_items():
    lab = [
        GroupRecord("l1", "L1", ("site:x/1",), "test"),
        GroupRecord("l2", "L2", ("site:x/2",), "train"),
    ]
    pool = [
        GroupRecord("p1", "P1", ("site:x/1",)),  # shares a key with an eval group
        GroupRecord("p2", "P2", ()),  # near-duplicate of both labelled images
        GroupRecord("p3", "P3", ("site:x/9",)),
    ]
    out = bridge_groups(lab, pool, [], [], [("P2", "L1"), ("P2", "L2")], eval_shas=["L1"])
    assert out.labelled["L1"] != out.labelled["L2"]  # P2 did not chain them
    assert set(out.withheld) == {"P1", "P2"}
    assert "labelled eval" in out.withheld["P1"] and "labelled image" in out.withheld["P2"]
    assert "P3" not in out.withheld


def test_pool_keys_builds_the_new_group_keys():
    assert pool_keys("src", site_id="s1", survey_id="sv", doi="10.1/ABC", sequence_id="q") == [
        "doi:10.1/abc",
        "seq:src/q",
        "site:src/s1",
        "survey:sv",
    ]
    assert pool_keys("src") == []


# --------------------------------------------------------------------- config, registry, cli


def test_pool_yaml_loads_and_registry_set():
    cfg = load_pool_config()
    assert (cfg.max_source_share, cfg.max_region_share) == (0.40, 0.35)
    assert POOL == ("pool",) and "pool" not in V11_REQUIRED
    with pytest.raises(PoolConfigError):
        PoolConfig.from_dict({"bogus": 1})
    with pytest.raises(PoolConfigError):
        PoolConfig.from_dict({"caps": {"max_source_share": 0}})


def test_confirm_rules_load_from_yaml(tmp_path):
    p = tmp_path / "d.yaml"
    p.write_text("rules:\n  knn_k: 20\n  cos_copy: 0.8\n")
    rules = ConfirmRules.from_yaml(p)
    assert (rules.knn_k, rules.cos_copy, rules.cos_agree) == (20, 0.8, 0.50)
    p.write_text("rules:\n  nope: 1\n")
    with pytest.raises(ValueError):
        ConfirmRules.from_yaml(p)
    assert ConfirmRules.from_yaml("configs/dedup.yaml").knn_k == 10


def test_cli_release_gate_pool(tmp_path):
    from marinedata.cli import build_parser

    rows = _rows()
    d = tmp_path / "pool"
    d.mkdir()
    (d / "pool.jsonl").write_text("\n".join(json.dumps(r) for r in rows))
    inp = _inputs(rows)
    (d / "pool-context.json").write_text(
        json.dumps(
            {
                "labelled": list(inp.labelled),
                "privacy_scanned": len(rows),
                "dedup_run": dict(inp.dedup_run),
                "inputs_digest": "d1",
                "eval_ids": inp.eval_ids,
            }
        )
    )
    np.save(d / "pool-emb.npy", inp.pool_emb)
    np.save(d / "eval-emb.npy", inp.eval_emb)
    (d / "harvest-policy.json").write_text(
        json.dumps(
            {
                "version": 1,
                "rows": [{"host": "media.example.org", "fetched_at": "t", "verdict": "allowed"}],
            }
        )
    )
    gates = tmp_path / "GATES.json"
    args = build_parser().parse_args(["release", "gate", "--pool", str(d), "--gates", str(gates)])
    assert args.func(args) == 0
    assert json.loads(gates.read_text())["pool"]["passed"] is True
    (d / "harvest-policy.json").write_text('{"version": 1, "rows": []}')
    assert args.func(args) == 1
    assert json.loads(gates.read_text())["pool"]["passed"] is False
