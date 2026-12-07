"""seatizen-36 -> rs-benthic-v1: the 36 segmentation categories of Zenodo 12819157 v1.0.0.

The category names and COCO ids are the ``categories`` array of segmentation_annotations.json
(read 2026-11-12). The crosswalk must cover all 36, point only at existing nodes, and raise on a
label it does not know when the harmonizer is strict.
"""

from __future__ import annotations

import re

import pytest

from marinedata.harmonize import HarmonizationError, Harmonizer
from marinedata.schema import Axis, Fidelity

CATEGORIES: dict[str, int] = {
    "Acropore Digitised": 498, "Acropore Tabular": 500, "Algae Limestone": 520,
    "Algae assembly": 523, "Clam": 518, "Dead coral": 509, "Millepore": 507,
    "No acropore Branched": 501, "No acropore Encrusting": 502,
    "No acropore Foliaceous": 503, "No acropore Massive": 504,
    "No acropore Sub massive": 505, "Rock": 491, "Sand": 488, "Scrap": 489,
    "Sponge": 512, "Waste": 494, "fish": 510, "Acropore Branched": 497,
    "Algae Drawn up": 521, "Homo sapiens": 525, "Living Coral": 526,
    "Sea urchins": 513, "Soft coral": 524, "Syringodium isoetifolium": 484,
    "Trample": 493, "sea cucumber": 482, "Acropore Sub-massive": 499,
    "Bleached coral": 527, "No acropore Solitary": 506, "Other starfish": 515,
    "turtle": 1020, "Gorgon": 508, "Human object": 496, "Useless": 495, "Anemone": 517,
}  # fmt: skip

UNMAPPABLE = {"Scrap", "Human object", "Trample", "Useless"}


@pytest.fixture(scope="module")
def crosswalk(registry):
    return registry.crosswalk("seatizen-36")


@pytest.fixture(scope="module")
def target(registry):
    return next(s for s in registry.schemas if s.id == "rs-benthic-v1")


def test_category_list_has_36_entries():
    assert len(CATEGORIES) == 36


def test_every_category_has_exactly_one_edge(crosswalk):
    labels = [e.source_label for e in crosswalk.edges]
    assert sorted(labels) == sorted(CATEGORIES)
    assert len(labels) == len(set(labels))


def test_edge_ids_match_the_coco_category_ids(crosswalk):
    by_label = {e.source_label: e.source_label_id for e in crosswalk.edges}
    assert by_label == {k: str(v) for k, v in CATEGORIES.items()}


def test_only_the_expected_labels_are_255(crosswalk):
    gone = {e.source_label for e in crosswalk.edges if e.fidelity is Fidelity.UNMAPPABLE}
    assert gone == UNMAPPABLE
    for e in crosswalk.edges:
        if e.source_label in UNMAPPABLE:
            assert e.targets == {} and e.note, f"{e.source_label} needs a reason"


def test_targets_exist_in_the_target_schema(crosswalk, target):
    Harmonizer(crosswalk, target, strict=True)  # raises on a missing node


def test_scrap_is_not_silently_rubble(crosswalk):
    scrap = crosswalk.edge("Scrap")
    assert scrap is not None and scrap.targets.get(Axis.TAXON) != "RB"


def test_ambiguous_live_coral_goes_to_the_common_parent(crosswalk):
    assert crosswalk.edge("Living Coral").targets[Axis.TAXON] == "CNIDARIA"
    assert crosswalk.edge("Bleached coral").targets[Axis.CONDITION] == "BLEACHED"


def test_strict_harmonizer_raises_on_an_unmapped_label(crosswalk, target):
    with pytest.raises(HarmonizationError, match="no edge"):
        Harmonizer(crosswalk, target, strict=True).map_label("Acanthasters")


def test_non_strict_harmonizer_drops_an_unmapped_label(crosswalk, target):
    out = Harmonizer(crosswalk, target).map_label("Acanthasters")
    assert out.dropped and not out.labels


def test_mapped_label_resolves(crosswalk, target):
    out = Harmonizer(crosswalk, target, strict=True).map_label("Acropore Tabular")
    assert out.labels[Axis.TAXON].node_id == "HC_ACROPORA"
    assert out.labels[Axis.FORM].node_id == "CT"


def test_source_entry_is_held_out_wio_noncommercial(registry):
    src = registry.source("seatizen-seg")
    # Zenodo license.id says cc-by-4.0 but the Usage Notes say non-commercial: the stricter wins.
    assert src.licence.id == "CC-BY-NC-4.0"
    assert src.access_class == "restricted-nc"
    assert src.redistribution == "unknown"
    assert src.loader.crosswalk_id == "seatizen-36"
    assert src.verification.method == "dataset-card"
    assert "held-out" in src.tags and "wio-test" in src.tags
    assert src.split_group.template.startswith("seatizen-session/")
    assert src.split_group.pattern is not None
    m = re.match(src.split_group.pattern, "20210617_ATF-Europa_ASV-00_00879")
    assert m and m.group(1) == "20210617_ATF-Europa_ASV-00"
