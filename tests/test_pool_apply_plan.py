"""scripts/pool_apply_plan.py: source exclusion, low-visibility rule, caps re-applied (r24)."""

from __future__ import annotations

import importlib.util
from pathlib import Path

SPEC = importlib.util.spec_from_file_location(
    "pool_apply_plan", Path(__file__).resolve().parents[1] / "scripts" / "pool_apply_plan.py"
)
mod = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(mod)


def _row(i: int, source: str, region: str, reason: str | None = None) -> dict:
    return {
        "image_sha256": f"{source}-{i}",
        "source_id": source,
        "region": region,
        "excluded_reason": reason,
    }


def test_exclusion_lowvis_and_caps_reset() -> None:
    rows = (
        [_row(i, "a", "R1") for i in range(40)]
        + [_row(i, "b", "R2") for i in range(40)]
        + [_row(i, "c", "R3") for i in range(40)]
        + [_row(i, "x", "R4") for i in range(10)]
        + [_row(100, "a", "R1", "cap_source"), _row(101, "a", "R1", "cascade:blurry")]
    )
    plan = {
        "excluded_sources": {"x": "out_of_scope_open_water_camera"},
        "low_visibility_rules": {"b": {"rms_contrast": 0.1}},
    }
    feats = {"b": {f"b-{i}": {"rms_contrast": 0.05 if i < 10 else 0.2} for i in range(40)}}
    out = mod.apply_plan(rows, plan, feats)
    why = {r["image_sha256"]: r["excluded_reason"] for r in out}
    assert {why[f"x-{i}"] for i in range(10)} == {"out_of_scope_open_water_camera"}
    assert [why[f"b-{i}"] for i in range(12)].count("low_visibility") == 10
    assert why["a-101"] == "cascade:blurry"  # existing reasons survive
    assert (
        sum(1 for r in out if r["source_id"] == "a" and not r["excluded_reason"])
        <= 0.4 * len([r for r in out if not r["excluded_reason"]]) + 1e-9
    )


def test_plan_cascade_off_sources_validated(tmp_path):
    import pytest

    from marinedata.curate.pool_plan import load_plan

    good = tmp_path / "p.yaml"
    good.write_text("cascade_off_sources:\n  a: 'evidence sha 1'\n")
    assert load_plan(good)["cascade_off_sources"] == {"a": "evidence sha 1"}
    bad = tmp_path / "q.yaml"
    bad.write_text("cascade_off_sources:\n  a: ''\n")
    with pytest.raises(ValueError, match="cascade_off_sources"):
        load_plan(bad)
    assert load_plan(tmp_path / "p.yaml")["excluded_sources"] == {}
