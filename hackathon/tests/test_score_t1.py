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
    res = score_t1(REF, sub(["a", "b", "b", "b", "a", "a"]), scored=None)
    assert res["macro_f1"] == pytest.approx((2 / 3 + 0.8 + 0) / 3)
    assert res["accuracy"] == pytest.approx(4 / 6)
    assert res["cover_mae"] == pytest.approx(25.0)
    assert res["per_class_f1"]["c"] == 0.0 and res["n_points"] == 6 and res["n_images"] == 2


def test_perfect_prediction():
    res = score_t1(REF, sub([r["label"] for r in REF]), scored=None)
    assert res["macro_f1"] == 1.0 and res["cover_mae"] == 0.0


def test_explicit_cover_file_overrides_derived_cover():
    cover = [
        {"image_id": "1", "a": "0.5", "b": "0.5", "c": "0"},
        {"image_id": "2", "a": "0.5", "b": "0", "c": "0.5"},
    ]
    res = score_t1(
        REF, sub(["a", "b", "b", "b", "a", "a"]), cover, classes=["a", "b", "c"], scored=None
    )
    assert res["cover_mae"] == 0.0 and res["macro_f1"] < 1.0


def test_missing_point_is_an_error_and_unknown_class_is_an_error():
    with pytest.raises(SubmissionError, match="no prediction"):
        score_t1(REF, sub(["a"] * 6)[:-1])
    with pytest.raises(SubmissionError, match="unknown class"):
        score_t1(REF, sub(["a", "a", "a", "a", "a", "zzz"]), classes=["a", "b", "c"], scored=None)


def test_empty_reference_is_rejected():
    with pytest.raises(SubmissionError, match="placeholder"):
        score_t1([], [])


# Hidden-test shape: HC and SC are annotated, everything else is -1 (unlabelled).
HREF = [
    {"image_id": "1", "point_id": "p1", "x": "0", "y": "0", "label": "HC"},
    {"image_id": "1", "point_id": "p2", "x": "0", "y": "0", "label": "HC"},
    {"image_id": "1", "point_id": "p3", "x": "0", "y": "0", "label": "SC"},
    {"image_id": "1", "point_id": "p4", "x": "0", "y": "0", "label": "-1"},
    {"image_id": "2", "point_id": "p1", "x": "0", "y": "0", "label": "HC"},
    {"image_id": "2", "point_id": "p2", "x": "0", "y": "0", "label": "SC"},
    {"image_id": "2", "point_id": "p3", "x": "0", "y": "0", "label": "-1"},
    {"image_id": "2", "point_id": "p4", "x": "0", "y": "0", "label": "-1"},
]
HPRED = ["HC", "SC", "SC", "HC", "HC", "ALGAE", "SC", "HC"]


def hsub(preds):
    return [
        {"image_id": r["image_id"], "point_id": r["point_id"], "pred_class": c}
        for r, c in zip(HREF, preds, strict=True)
    ]


def test_hc_sc_only_ignores_unlabelled_points_hand_computed():
    # Labelled points (5): truth HC,HC,SC,HC,SC vs pred HC,SC,SC,HC,ALGAE; the -1 points are ignored.
    # HC: tp2 fp0 fn1 -> F1 0.8.  SC: tp1 fp1 fn1 -> F1 0.5.  macro-F1 0.65, accuracy 3/5.
    # Cover (denominator = all 4 points per image, -1 included), pp:
    #   img1 true HC .50 SC .25, pred HC .50 (p1,p4) SC .50 (p2,p3) -> errors 0, 25
    #   img2 true HC .25 SC .25, pred HC .50 (p1,p4) SC .25 (p3)    -> errors 25, 0   => MAE 12.5
    res = score_t1(HREF, hsub(HPRED))
    assert res["macro_f1"] == pytest.approx(0.65)
    assert res["accuracy"] == pytest.approx(0.6)
    assert res["cover_mae"] == pytest.approx(12.5)
    assert res["cover_mae_per_class"] == {"HC": pytest.approx(12.5), "SC": pytest.approx(12.5)}
    assert set(res["per_class_f1"]) == {"HC", "SC"}
    assert res["n_points"] == 5 and res["n_points_ignored"] == 3
    # The prediction on a -1 point changes cover but never F1.
    other = score_t1(HREF, hsub(["HC", "SC", "SC", "SC", "HC", "ALGAE", "ALGAE", "ALGAE"]))
    assert other["macro_f1"] == pytest.approx(0.65)
    assert other["cover_mae"] != pytest.approx(12.5)


def test_hc_sc_reference_without_any_labelled_point_is_rejected():
    only_unlabelled = [{**r, "label": "-1"} for r in HREF]
    with pytest.raises(SubmissionError, match="no labelled points"):
        score_t1(only_unlabelled, hsub(HPRED))


def test_t4_scores_like_t1_and_validates_selection():
    preds = sub([r["label"] for r in REF])
    assert score_t4(REF, preds, scored=None)["macro_f1"] == 1.0
    assert score_t4(HREF, hsub(HPRED))["macro_f1"] == pytest.approx(0.65)
    bad = [{"image_id": "zz", "keep": "1"}]
    with pytest.raises(SubmissionError, match="not in the training split"):
        score_t4(REF, preds, bad, train_image_ids={"1", "2"}, scored=None)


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
    assert main(["--reference", ref, "--submission", ok]) == 2  # no HC/SC in this fake reference
    capsys.readouterr()
    href = dump("href.csv", HREF)
    hok = dump("hok.csv", hsub([r["label"] if r["label"] != "-1" else "ABIOTIC" for r in HREF]))
    assert main(["--reference", href, "--submission", hok]) == 0
    assert json.loads(capsys.readouterr().out)["macro_f1"] == 1.0
    bad = dump("bad.csv", [{"image_id": "1", "point_id": "p1", "wrong": "a"}])
    assert main(["--reference", ref, "--submission", bad]) == 2
