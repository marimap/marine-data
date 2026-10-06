"""T3 metric: mAP@0.5 (primary) and count MAE (secondary).

``map50`` follows pycocotools' AP at IoU 0.5 with 101 recall points: detections are ranked by score
across all images, each takes the unmatched reference box of its class with the best IoU (>= 0.5),
precision is made monotone, and the mean is taken over classes that have reference boxes.
``count_mae`` is the mean over reference images of ``|predicted count - true count|`` where the
predicted count is the number of detections with ``score >= COUNT_SCORE_THRESHOLD``.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from collections.abc import Sequence

import numpy as np

from .schemas import (
    T3_REFERENCE_COLUMNS,
    SubmissionError,
    _missing_columns,
    raise_if,
    read_csv,
    validate_t3_submission,
    with_meta,
)

IOU_THRESHOLD = 0.5
COUNT_SCORE_THRESHOLD = 0.5


def iou_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """IoU between (N,4) and (M,4) xyxy boxes."""
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)))
    ix0 = np.maximum(a[:, None, 0], b[None, :, 0])
    iy0 = np.maximum(a[:, None, 1], b[None, :, 1])
    ix1 = np.minimum(a[:, None, 2], b[None, :, 2])
    iy1 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(ix1 - ix0, 0, None) * np.clip(iy1 - iy0, 0, None)
    area_a = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    area_b = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    union = area_a[:, None] + area_b[None, :] - inter
    return np.where(union > 0, inter / np.where(union > 0, union, 1), 0.0)


def average_precision(
    dets: list[tuple[str, float, np.ndarray]], gts: dict[str, np.ndarray]
) -> float:
    """COCO-style AP for one class. ``dets`` = (image_id, score, box); ``gts`` = image -> (G,4)."""
    n_gt = sum(len(v) for v in gts.values())
    if n_gt == 0:
        return float("nan")
    order = sorted(range(len(dets)), key=lambda i: -dets[i][1])  # stable: ties keep file order
    taken = {img: np.zeros(len(v), dtype=bool) for img, v in gts.items()}
    tp = np.zeros(len(order))
    for rank, i in enumerate(order):
        img, _score, box = dets[i]
        g = gts.get(img)
        if g is None or len(g) == 0:
            continue
        ious = iou_matrix(box[None, :], g)[0]
        ious[taken[img]] = -1.0
        j = int(np.argmax(ious))
        if ious[j] >= IOU_THRESHOLD:
            taken[img][j] = True
            tp[rank] = 1.0
    cum_tp = np.cumsum(tp)
    cum_fp = np.cumsum(1.0 - tp)
    recall = cum_tp / n_gt
    precision = cum_tp / np.maximum(cum_tp + cum_fp, 1e-12)
    for k in range(len(precision) - 2, -1, -1):  # monotone envelope
        precision[k] = max(precision[k], precision[k + 1])
    grid = np.linspace(0.0, 1.0, 101)
    idx = np.searchsorted(recall, grid, side="left")
    sampled = np.array([precision[i] if i < len(precision) else 0.0 for i in idx])
    return float(sampled.mean())


def _boxes(rows, cols=("x_min", "y_min", "x_max", "y_max")) -> np.ndarray:
    return np.array([[float(r[c]) for c in cols] for r in rows], dtype=float).reshape(-1, 4)


def score_t3(ref_rows, sub_rows, classes: Sequence[str] | None = None) -> dict:
    if not ref_rows:
        raise SubmissionError(["reference is empty (placeholder not replaced?)"])
    raise_if(_missing_columns(ref_rows, T3_REFERENCE_COLUMNS))
    images = sorted({r["image_id"] for r in ref_rows})
    raise_if(validate_t3_submission(sub_rows, images, classes))

    gt: dict[str, dict[str, list]] = defaultdict(lambda: defaultdict(list))
    for r in ref_rows:
        if r["label"]:
            gt[r["label"]][r["image_id"]].append(r)
    det: dict[str, list[tuple[str, float, np.ndarray]]] = defaultdict(list)
    for r in sub_rows:
        det[r["label"]].append((r["image_id"], float(r["score"]), _boxes([r])[0]))

    aps = {}
    for label, per_image in gt.items():
        gts = {img: _boxes(rows) for img, rows in per_image.items()}
        aps[label] = average_precision(det.get(label, []), gts)

    true_count = {img: 0 for img in images}
    for r in ref_rows:
        if r["label"]:
            true_count[r["image_id"]] += 1
    pred_count = {img: 0 for img in images}
    for r in sub_rows:
        if float(r["score"]) >= COUNT_SCORE_THRESHOLD:
            pred_count[r["image_id"]] += 1
    count_mae = sum(abs(pred_count[i] - true_count[i]) for i in images) / len(images)
    return {
        "map50": sum(aps.values()) / len(aps) if aps else 0.0,
        "count_mae": count_mae,
        "n_images": len(images),
        "n_reference_boxes": sum(true_count.values()),
        "ap50_per_class": aps,
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--reference", required=True, help="reference_t3.csv (organiser)")
    ap.add_argument("--submission", required=True, help="submission_t3.csv")
    ap.add_argument("--classes", help="classes JSON: restricts valid labels")
    ap.add_argument("--meta", help="submission_meta.json (adds open_only to the output)")
    args = ap.parse_args(argv)
    classes = None
    if args.classes:
        from .classes_io import read_class_names

        classes = read_class_names(args.classes)
    try:
        res = score_t3(read_csv(args.reference), read_csv(args.submission), classes)
        res = with_meta(res, args.meta)
    except SubmissionError as exc:
        print(f"INVALID SUBMISSION: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(res, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
