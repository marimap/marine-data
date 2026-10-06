import json

import pytest

from scoring.schemas import SubmissionError
from scoring.score_t1 import main, score_t1
from scoring.score_t4 import score_t4

REF = [
    {"image_id": "1", "point_id": "p1", "x": "0", "y": "0", "label": "a"},
    {"image_id": "1", "point_id": "p2", "x": "0", "y": "0", "label": "a"},
    {"image_id": "1", "point_id": "p3", "x": "0", "y": "0", "label": "b"},
    {"image_id": "1", "point_id": "p4", "x": "0", "y": "0", "label": "b"},
    {"image_id": "2", "point_id": "p1", "x": "0", "y": "0", "label": "a"},
    {"image_id": "2", "point_id": "p2", "x": "0", "y": "0", "label": "c"},
]


def sub(preds):
    keys = [(r["image_id"], r["point_id"]) for r in REF]
    return [
        {"image_id": i, "point_id": p, "pred_class": c}
        for (i, p), c in zip(keys, preds, strict=True)
    ]


def test_hand_computed_case():
    # a: tp2 fp1 fn1 -> F1 2/3; b: tp2 fp1 fn0 -> 0.8; c: 0.  Cover errors (pp): 25,25,0,50,0,50.
    res = score_t1(REF, sub(["a", "b", "b", "b", "a", "a"]))
    assert res["macro_f1"] == pytest.approx((2 / 3 + 0.8 + 0) / 3)
    assert res["accuracy"] == pytest.approx(4 / 6)
    assert res["cover_mae"] == pytest.approx(25.0)
    assert res["per_class_f1"]["c"] == 0.0 and res["n_points"] == 6 and res["n_images"] == 2


def test_perfect_prediction():
    res = score_t1(REF, sub([r["label"] for r in REF]))
    assert res["macro_f1"] == 1.0 and res["cover_mae"] == 0.0


def test_explicit_cover_file_overrides_derived_cover():
    cover = [
        {"image_id": "1", "a": "0.5", "b": "0.5", "c": "0"},
        {"image_id": "2", "a": "0.5", "b": "0", "c": "0.5"},
    ]
    res = score_t1(REF, sub(["a", "b", "b", "b", "a", "a"]), cover, classes=["a", "b", "c"])
    assert res["cover_mae"] == 0.0 and res["macro_f1"] < 1.0


def test_missing_point_is_an_error_and_unknown_class_is_an_error():
    with pytest.raises(SubmissionError, match="no prediction"):
        score_t1(REF, sub(["a"] * 6)[:-1])
    with pytest.raises(SubmissionError, match="unknown class"):
        score_t1(REF, sub(["a", "a", "a", "a", "a", "zzz"]), classes=["a", "b", "c"])


def test_empty_reference_is_rejected():
    with pytest.raises(SubmissionError, match="placeholder"):
        score_t1([], [])


def test_t4_scores_like_t1_and_validates_selection():
    preds = sub([r["label"] for r in REF])
    assert score_t4(REF, preds)["macro_f1"] == 1.0
    bad = [{"image_id": "zz", "keep": "1"}]
    with pytest.raises(SubmissionError, match="not in the training split"):
        score_t4(REF, preds, bad, train_image_ids={"1", "2"})


def test_cli_exit_codes(tmp_path, capsys):
    import csv

    def dump(name, rows):
        p = tmp_path / name
        with open(p, "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
        return str(p)

    ref = dump("ref.csv", REF)
    ok = dump("ok.csv", sub([r["label"] for r in REF]))
    assert main(["--reference", ref, "--submission", ok]) == 0
    assert json.loads(capsys.readouterr().out)["macro_f1"] == 1.0
    bad = dump("bad.csv", [{"image_id": "1", "point_id": "p1", "wrong": "a"}])
    assert main(["--reference", ref, "--submission", bad]) == 2
