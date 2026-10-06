import numpy as np
import pytest

from scoring.schemas import SubmissionError
from scoring.score_t3 import average_precision, iou_matrix, score_t3


def gt(image, label, box):
    return {
        "image_id": image,
        "label": label,
        "x_min": box[0],
        "y_min": box[1],
        "x_max": box[2],
        "y_max": box[3],
    }


def det(image, label, score, box):
    return {"image_id": image, "label": label, "score": score,
            "x_min": box[0], "y_min": box[1], "x_max": box[2], "y_max": box[3]}  # fmt: skip


A, FAR = (0, 0, 10, 10), (50, 50, 60, 60)


def test_iou():
    m = iou_matrix(
        np.array([[0, 0, 10, 10]], float), np.array([[0, 0, 10, 5], [20, 20, 30, 30]], float)
    )
    assert m[0].tolist() == [0.5, 0.0]


def test_ap_hand_computed_tp_fp_tp():
    # ranked TP(.9) FP(.8) TP(.7): recall .5/.5/1, precision envelope 1,2/3,2/3.
    # 101-point AP = (51 * 1 + 50 * 2/3) / 101
    ref = [gt("i1", "fish", A), gt("i2", "fish", A)]
    sub = [det("i1", "fish", 0.9, A), det("i2", "fish", 0.8, FAR), det("i2", "fish", 0.7, A)]
    res = score_t3(ref, sub)
    assert res["map50"] == pytest.approx((51 + 50 * 2 / 3) / 101)


def test_perfect_and_empty_submissions():
    ref = [gt("i1", "fish", A), gt("i2", "fish", A)]
    assert score_t3(ref, [det("i1", "fish", 1.0, A), det("i2", "fish", 1.0, A)])["map50"] == 1.0
    assert score_t3(ref, [])["map50"] == 0.0


def test_duplicate_detection_is_a_false_positive():
    ref = [gt("i1", "fish", A)]
    sub = [det("i1", "fish", 0.9, A), det("i1", "fish", 0.8, A)]
    # TP then FP: recall reaches 1 at precision 1 -> AP = 1.0
    assert score_t3(ref, sub)["map50"] == 1.0
    # FP ranked first: precision at recall 1 is 1/2
    sub = [det("i1", "fish", 0.9, FAR), det("i1", "fish", 0.8, A)]
    assert score_t3(ref, sub)["map50"] == pytest.approx(0.5)


def test_map_is_mean_over_classes_with_reference_boxes():
    ref = [gt("i1", "fish", A), gt("i1", "turtle", FAR)]
    sub = [
        det("i1", "fish", 0.9, A)
    ]  # turtle never detected -> AP 0; a class with no GT is ignored
    res = score_t3(ref, sub)
    assert res["map50"] == pytest.approx(0.5)
    assert set(res["ap50_per_class"]) == {"fish", "turtle"}


def test_wrong_class_does_not_match():
    ref = [gt("i1", "fish", A)]
    assert score_t3(ref, [det("i1", "turtle", 0.9, A)])["map50"] == 0.0


def test_count_mae_hand_computed():
    # i1 has 2 boxes, i2 none (empty label row). Detections >= 0.5: i1 -> 2, i2 -> 1.
    ref = [gt("i1", "fish", A), gt("i1", "fish", FAR), gt("i2", "", (0, 0, 0, 0))]
    sub = [det("i1", "fish", 0.9, A), det("i1", "fish", 0.6, FAR), det("i1", "fish", 0.3, (20, 20, 30, 30)),
           det("i2", "fish", 0.8, A)]  # fmt: skip
    res = score_t3(ref, sub)
    assert res["count_mae"] == pytest.approx(0.5) and res["n_reference_boxes"] == 2


def test_invalid_submissions():
    ref = [gt("i1", "fish", A)]
    with pytest.raises(SubmissionError, match="unknown image_id"):
        score_t3(ref, [det("zz", "fish", 0.9, A)])
    with pytest.raises(SubmissionError, match="x_max > x_min"):
        score_t3(ref, [det("i1", "fish", 0.9, (10, 0, 0, 10))])
    with pytest.raises(SubmissionError, match=r"outside \[0, 1\]"):
        score_t3(ref, [det("i1", "fish", 1.5, A)])
    with pytest.raises(SubmissionError, match="unknown label"):
        score_t3(ref, [det("i1", "shark", 0.9, A)], classes=["fish"])
    with pytest.raises(SubmissionError, match="placeholder"):
        score_t3([], [])


def test_average_precision_no_gt_is_nan():
    assert np.isnan(average_precision([], {}))
