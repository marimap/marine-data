import numpy as np
import pytest

from starter.load_data import (
    T1ImageDataset,
    T1PointDataset,
    T3DetectionDataset,
    index_shards,
    load_images,
    norm_split,
)
from starter.selection import apply_selection
from tests.synth import sha


def test_index_and_records_cover_both_shard_naming_schemes(pkg):
    root, truth = pkg
    assert len(index_shards(root)) == truth["n_images"]
    records = load_images(root)
    assert len(records) == truth["n_images"]
    assert {r.split for r in records} == {"train", "validation", "test"}
    assert records[0].open().size == (64, 64)
    assert all(r.license == "CC-BY-4.0" and r.attribution for r in records)


def test_norm_split_aliases():
    assert norm_split("VAL") == "validation" and norm_split("train") == "train"


def test_t1_image_dataset_maps_taxa_to_classes_from_file(pkg):
    root, truth = pkg
    ds = T1ImageDataset(root, "train")
    assert ds.class_names == ["hard_coral", "algae", "sand"]
    assert len(ds) == 8
    item = next(ds[i] for i in range(len(ds)) if ds.records[i].image_id == sha(0))
    assert item["xy"].shape == (4, 2) and item["labels"].dtype == np.int64
    want = [ds.class_to_idx[{"T_HC1": "hard_coral", "T_HC2": "hard_coral", "T_AL": "algae",
                             "T_SB": "sand"}[t]] for _, t in truth["points"][sha(0)]]  # fmt: skip
    assert item["labels"].tolist() == want


def test_t1_test_split_has_points_but_no_labels(pkg):
    ds = T1ImageDataset(pkg[0], "test")
    assert len(ds) == 2
    assert (ds[0]["labels"] == -1).all() and ds[0]["xy"].shape == (4, 2)


def test_t1_point_dataset_patches(pkg):
    pts = T1PointDataset(T1ImageDataset(pkg[0], "train"), patch_px=32, out_px=16)
    assert len(pts) == 8 * 4
    patch, label, _ = pts[0]
    assert tuple(patch.shape) == (3, 16, 16) and 0 <= label < 3


def test_t1_unknown_split_raises(pkg):
    with pytest.raises(ValueError):
        T1ImageDataset(pkg[0], "nope")


def test_t3_dataset_classes_from_train_boxes_and_pixel_boxes(pkg):
    ds = T3DetectionDataset(pkg[0], "train")
    assert ds.class_names == ["fish_a", "fish_b"]
    img, target = next(ds[i] for i in range(len(ds)) if ds.records[i].image_id == sha(0))
    assert tuple(img.shape) == (3, 64, 64)
    assert target["boxes"].tolist() == [[8.0, 8.0, 24.0, 20.0]]
    assert target["labels"].tolist() == [1]
    assert len(T3DetectionDataset(pkg[0], "test")) == 2


def test_apply_selection_drops_relabels_and_does_not_mutate():
    points = {"a": [("0", 0.1, 0.1, "x"), ("1", 0.2, 0.2, "y")], "b": [("0", 0.3, 0.3, "x")]}
    sel = [
        {"image_id": "b", "keep": "0", "point_id": "", "relabel": ""},
        {"image_id": "a", "keep": "0", "point_id": "0", "relabel": ""},
        {"image_id": "a", "keep": "1", "point_id": "1", "relabel": "z"},
    ]
    out = apply_selection(points, sel)
    assert out == {"a": [("1", 0.2, 0.2, "z")]}
    assert points["a"][1][3] == "y" and "b" in points


def test_config_and_flavour_select_open_and_nc_folders(tmp_path):
    from tests.synth import make_package

    make_package(tmp_path / "open" / "coral-points", tag="o")
    make_package(tmp_path / "nc" / "coral-points", tag="n")
    make_package(tmp_path / "open" / "fish-boxes", tag="f")
    opened = T1ImageDataset(tmp_path, "train", config="coral-points", flavour="open")
    full = T1ImageDataset(tmp_path, "train", config="coral-points", flavour="full")
    assert (len(opened), len(full)) == (8, 16)
    assert {r.repo for r in opened.records} == {"open"}
    assert {r.repo for r in full.records} == {"open", "nc"}
    assert {r.license for r in full.records if r.repo == "nc"} == {"CC-BY-NC-4.0"}
    assert full.class_names == opened.class_names  # class file found inside the config folder
    fish = T3DetectionDataset(tmp_path, "train", config="fish-boxes", flavour="full")
    assert len(fish) == 8 and fish.class_names == ["fish_a", "fish_b"]
    with pytest.raises(ValueError, match="flavour"):
        T1ImageDataset(tmp_path, "train", flavour="everything")
    with pytest.raises(FileNotFoundError):
        T1ImageDataset(tmp_path / "empty", "train")
