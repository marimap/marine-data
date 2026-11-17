"""Pool card: the low-visibility rule paragraph survives for a plan with two rule sources, and
the upstream-record count is the row count of the attribution table. Offline."""

from __future__ import annotations

import json

import pyarrow as pa
import pyarrow.parquet as pq

from marinedata.pool_export import card_section
from marinedata.pool_qc_card import _lowvis_paragraphs

RULE = {"laplacian_var": 38.87535163613001, "rms_contrast": 0.02197887723322585}
LV = {
    "seed": 0,
    "items": {"fit": 224, "eval": 176},
    "fit": {"kept": 86, "reef_decided": 1.0, "unsure_share": 0.081},
    "eval": {"kept": 107, "reef_decided": 1.0, "unsure_share": 0.047},
    "no_filter": {"eval": {"kept": 176, "unsure_share": 0.318}},
    "rule": RULE,
}
AUDITS = {"imos-auv-pool": {"verdict": "PASS", "precision": 1.0, "n_kept_decided": 359}}


def _plan(rules):
    return {"name": "plan-d", "low_visibility_rules": rules}


def _pool(tmp_path, lv):
    (tmp_path / "lowvis-rule.json").write_text(json.dumps(lv))
    return tmp_path


def test_fitted_paragraph_and_reuse_sentence(tmp_path):
    pool = _pool(tmp_path, {**LV, "source": "seatizen-sessions"})
    out = "\n".join(
        _lowvis_paragraphs(
            pool, _plan({"seatizen-sessions": RULE, "imos-auv-pool": dict(RULE)}), AUDITS
        )
    )
    assert out.startswith("**Low-visibility rule (seatizen-sessions).** Rows are excluded")
    assert "laplacian_var >= 38.88 and rms_contrast >= 0.02198" in out
    assert (
        "plan-d applies the same rule unchanged (not refitted) to `imos-auv-pool`, whose P5 "
        "audit passed (kept-precision 1.000, 359/359 decided)."
    ) in out


def test_single_rule_legacy_file_without_source_key(tmp_path):
    out = "\n".join(_lowvis_paragraphs(_pool(tmp_path, LV), _plan({"seatizen-sessions": RULE}), {}))
    assert "Low-visibility rule (seatizen-sessions)" in out
    assert "applies the same rule" not in out


def test_different_thresholds_are_not_called_unchanged(tmp_path):
    pool = _pool(tmp_path, {**LV, "source": "seatizen-sessions"})
    other = {**RULE, "rms_contrast": 0.5}
    out = "\n".join(
        _lowvis_paragraphs(pool, _plan({"seatizen-sessions": RULE, "imos-auv-pool": other}), AUDITS)
    )
    assert "unchanged" not in out


def test_upstream_record_count_is_the_table_row_count(tmp_path):
    rows = [{"source_id": "a", "kind": "record"}] * 3 + [
        {"source_id": "a", "kind": "source"},
        {"source_id": "b", "kind": "source"},
    ]
    path = tmp_path / "ATTRIBUTION.parquet"
    pq.write_table(pa.Table.from_pylist(rows), path)
    # card_section needs the full attribution columns; give it the minimum it renders
    full = [
        {
            **r, "doi": "", "url": "u", "creator": "c", "licence_id": "L", "licence_url": "lu",
            "n_images": 1,
        }
        for r in rows
    ]  # fmt: skip
    pq.write_table(pa.Table.from_pylist(full), path)
    assert "2 source(s), 5 upstream record(s)." in card_section(path)
