"""End-to-end smoke runs of each baseline on the tiny synthetic package (CPU, seconds)."""

import csv
import json
import urllib.error
from dataclasses import replace

import pytest
import torch

from scoring.schemas import read_csv, read_submission_meta, validate_selection
from scoring.score_t1 import main as score_t1_main
from scoring.score_t1 import score_t1
from scoring.score_t3 import main as score_t3_main
from scoring.score_t4 import main as score_t4_main
from starter import baseline_t1, baseline_t3, t4_train_fixed
from starter.features import pick_device
from tests.synth import SIZE, T1_CLASSES

DEVICE = torch.device("cpu")


def _write(path, rows):
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def test_pick_device_is_valid():
    assert pick_device("auto").type in {"cpu", "cuda", "mps"}


def test_t1_baseline_smoke(pkg, tmp_path):
    root, truth = pkg
    cfg = baseline_t1.T1Config(weights="none", epochs=3, patch_px=24, out_px=32, batch=16)
    metrics = baseline_t1.run_t1(root, None, tmp_path, cfg, DEVICE)
    assert 0.0 <= metrics["validation"]["macro_f1"] <= 1.0
    meta = read_submission_meta(tmp_path / "submission_meta.json")
    assert meta["training_data"] == {"configs": ["coral-points"], "flavour": "open"}
    sub = read_csv(tmp_path / "submission_t1.csv")
    assert len(sub) == 2 * 4  # 2 test images x 4 points
    names = [c["name"] for c in T1_CLASSES["classes"]]
    assert {r["pred_class"] for r in sub} <= set(names)
    cover = read_csv(tmp_path / "cover_t1.csv")
    assert all(abs(sum(float(r[c]) for c in names) - 1.0) < 1e-6 for r in cover)
    # the written submission passes the official validator against the test points
    ref = [
        {
            "image_id": r["image_id"],
            "point_id": r["point_id"],
            "x": "0",
            "y": "0",
            "label": r["pred_class"],
        }
        for r in sub
    ]
    assert score_t1(ref, sub, cover, names, scored=None)["macro_f1"] == 1.0
    _write(tmp_path / "ref.csv", [{**r, "label": "HC"} for r in ref])  # HC is a scored class
    args = [
        "--reference",
        str(tmp_path / "ref.csv"),
        "--submission",
        str(tmp_path / "submission_t1.csv"),
    ]
    assert score_t1_main(args + ["--cover", str(tmp_path / "cover_t1.csv")]) == 0


def test_t3_baseline_smoke(pkg, tmp_path):
    root, _ = pkg
    metrics = baseline_t3.run_t3(
        root, None, tmp_path, "fasterrcnn", "none", epochs=1, batch=2, lr=0.005,
        min_size=SIZE, max_size=SIZE, device=DEVICE, max_images=4,
    )  # fmt: skip
    assert 0.0 <= metrics["validation"]["map50"] <= 1.0
    assert (tmp_path / "submission_t3.csv").exists()
    assert read_submission_meta(tmp_path / "submission_meta.json")["training_data"]["configs"] == [
        "fish-boxes"
    ]
    rows = read_csv(tmp_path / "submission_t3.csv")
    # whatever it detected must be schema-valid; score the file against a one-box reference
    ref = [{"image_id": "x", "label": "fish_a", "x_min": 0, "y_min": 0, "x_max": 5, "y_max": 5}]
    _write(tmp_path / "ref.csv", [{k: str(v) for k, v in r.items()} for r in ref])
    if rows:
        ids = sorted({r["image_id"] for r in rows})
        _write(tmp_path / "ref.csv", [{**ref[0], "image_id": i} for i in ids])
        assert score_t3_main(
            ["--reference", str(tmp_path / "ref.csv"), "--submission", str(tmp_path / "submission_t3.csv")]
        ) == 0  # fmt: skip


def test_t3_max_images_also_caps_the_prediction_split(pkg, tmp_path, monkeypatch):
    root, _ = pkg
    seen = []

    def spy(model, ds, class_names, device, batch=4):
        seen.append(len(ds))
        return []

    monkeypatch.setattr(baseline_t3, "detect", spy)
    baseline_t3.run_t3(
        root, None, tmp_path, "fasterrcnn", "none", epochs=0, batch=2, lr=0.005,
        min_size=SIZE, max_size=SIZE, device=DEVICE, max_images=1,
    )  # fmt: skip
    assert seen == [1, 1]  # validation scoring and test-split prediction, one image each


def test_t3_retinanet_builds():
    model = baseline_t3.build_model("retinanet", 2, "none", SIZE, SIZE)
    assert model.head.classification_head.num_classes == 3


def test_t4_fixed_recipe_is_frozen():
    assert t4_train_fixed.config_digest() == t4_train_fixed.FIXED_CONFIG_SHA256
    tweaked = replace(t4_train_fixed.FIXED_CONFIG, epochs=1)
    assert t4_train_fixed.config_digest(tweaked) != t4_train_fixed.FIXED_CONFIG_SHA256
    with pytest.raises(RuntimeError, match="frozen"):
        t4_train_fixed.run_fixed(".", None, None, ".", DEVICE, cfg=tweaked)


def test_t4_fixed_smoke_with_selection(pkg, tmp_path):
    root, truth = pkg
    train_ids = [i for i, _ in list(truth["points"].items())[:8]]
    selection = [
        {"image_id": train_ids[0], "keep": "0", "point_id": "", "relabel": ""},
        {"image_id": train_ids[1], "keep": "1", "point_id": "0", "relabel": "ABIOTIC"},
    ]
    _write(tmp_path / "selection.csv", selection)
    try:
        metrics = t4_train_fixed.run_fixed(
            root, None, tmp_path / "selection.csv", tmp_path / "out", DEVICE
        )
    except urllib.error.URLError:
        pytest.skip("official torchvision ImageNet weights not cached and no network")
    assert 0.0 <= metrics["validation"]["macro_f1"] <= 1.0
    preds = tmp_path / "out" / "submission_t1.csv"
    assert len(read_csv(preds)) == 8
    # organiser side: validate the selection and score predictions as T1
    ref = [
        {"image_id": r["image_id"], "point_id": r["point_id"], "x": "0", "y": "0", "label": "HC"}
        for r in read_csv(preds)
    ]
    _write(tmp_path / "ref.csv", ref)
    ids = tmp_path / "ids.txt"
    ids.write_text("\n".join(train_ids))
    assert score_t4_main(
        ["--reference", str(tmp_path / "ref.csv"), "--predictions", str(preds),
         "--selection", str(tmp_path / "selection.csv"), "--train-image-ids", str(ids)]
    ) == 0  # fmt: skip
    assert validate_selection(read_csv(tmp_path / "selection.csv"), set(train_ids)) == []
    json.dumps(metrics)
