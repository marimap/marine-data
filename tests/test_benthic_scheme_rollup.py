"""benthic-coarse / benthic-cover roll up through the label scheme (L1, L2, L9, L11).

Synthetic per-image ``class_counts`` only: no network, no files. The rollup reads each source's
native labels through ``labels.map_label`` (the resolver behind the LUT), so 255 pixels are void.
"""

from __future__ import annotations

import json

import numpy as np
import pytest

from marinedata import labels
from marinedata.registry import Registry
from marinedata.task_layers.configs import benthic

COARSE = "benthic-coarse"


@pytest.fixture(scope="module")
def registry() -> Registry:
    return Registry.load()


def _rollup(monkeypatch, registry, source, native_counts):
    """One image of ``source`` with ``native_counts`` through the real benthic builders."""
    record = {"sha256": "img", "class_counts": json.dumps(native_counts)}
    monkeypatch.setattr(benthic, "_point_records", lambda base, sid: [])
    monkeypatch.setattr(
        benthic,
        "_mask_records",
        lambda base, sid: [record] if sid == source else [],
    )
    monkeypatch.setattr(benthic, "ROLLUP_MASK_SOURCES", (source,))
    monkeypatch.setattr(benthic, "_load_label_status", lambda base: {})
    cover = benthic.build_benthic_cover_config(registry, ".").rows
    coarse = benthic.build_benthic_coarse_config(registry, ".").rows
    assert len(cover) == len(coarse) == 1
    return cover[0], coarse[0]


def _cover(row):
    return json.loads(row["benthic_cover"])


def test_v1_other_coral_alive_is_void_in_coarse_and_coral_in_binary():
    """a) the L2 ids: soft coral may hide in them, so no HC; but they are coral."""
    for label in ("other coral alive", "other coral bleached"):
        pixel = next(k for k, v in _ids("coralscapes").items() if v == label)
        mask = np.array([[pixel]])
        assert labels.remap_mask(mask, "coralscapes", COARSE)[0, 0] == labels.IGNORE_INDEX
        binary = labels.remap_mask(mask, "coralscapes", "coral-binary")[0, 0]
        assert labels.class_names("coral-binary")[binary] == "CORAL"


def _ids(source):
    from marinedata import label_schemes as ls

    return ls.source_spec(source).ids


def test_dead_coral_is_not_counted_as_hc(monkeypatch, registry):
    """b) dead coral is void under the scheme default, not HC."""
    cover, _ = _rollup(monkeypatch, registry, "coralscapes", {"other coral dead": 50, "sand": 50})
    assert "HC" not in _cover(cover)
    assert _cover(cover) == {"ABIOTIC": 1.0}


def test_algae_is_emitted(monkeypatch, registry):
    """c) the scheme's ALGAE class is counted (it used to be 'unknown')."""
    cover, _ = _rollup(
        monkeypatch, registry, "coralscapes", {"algae covered substrate": 30, "sand": 70}
    )
    assert _cover(cover) == pytest.approx({"ALGAE": 0.3, "ABIOTIC": 0.7})


def test_void_pixels_leave_the_denominator(monkeypatch, registry):
    """d) half water + half hard coral is 100 % HC, not 50 %."""
    cover, coarse = _rollup(
        monkeypatch, registry, "coralscapes", {"background": 500, "branching alive": 500}
    )
    assert _cover(cover) == {"HC": 1.0}
    assert coarse["benthic_dominant"] == "HC"


def test_other_coral_is_void_not_hc_in_the_rollup(monkeypatch, registry):
    cover, _ = _rollup(
        monkeypatch, registry, "coralscapes", {"other coral alive": 60, "branching alive": 40}
    )
    assert _cover(cover) == {"HC": 1.0}


def test_fish_is_void_in_benthic_coarse(monkeypatch, registry):
    """f) fish are not benthos: 255, not OTHER_FAUNA."""
    cover, _ = _rollup(monkeypatch, registry, "coralscapes", {"fish": 40, "sand": 60})
    assert _cover(cover) == {"ABIOTIC": 1.0}
    assert labels.map_label("coralscapes", "fish", COARSE) is None


def test_non_dense_source_has_null_cover(monkeypatch, registry):
    """e) painted-subset masks (255 = unannotated) give no cover, dominant or present."""
    assert labels.is_dense("reef-support-benthic-own") is False
    cover, coarse = _rollup(
        monkeypatch, registry, "reef-support-benthic-own", {"Hard Coral": 90, "Soft Coral": 10}
    )
    assert cover["benthic_cover"] is None and cover["benthic_present"] is None
    assert cover["benthic_dominant"] is None and coarse["benthic_dominant"] is None


def test_unknown_only_for_labels_the_source_does_not_define(monkeypatch, registry):
    cover, _ = _rollup(monkeypatch, registry, "coralscapes", {"not a label": 10, "sand": 90})
    assert _cover(cover) == {"ABIOTIC": 1.0}
