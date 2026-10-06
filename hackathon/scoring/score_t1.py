"""T1 metric: macro-F1 over points (primary) and per-image cover MAE (secondary).

``macro_f1`` is the unweighted mean of per-class F1 over the classes that occur in the reference
(support > 0). A reference point with no prediction counts as wrong. ``cover_mae`` is the mean over
images and classes of ``|predicted cover - true cover|`` in percentage points; cover is the fraction
of an image's reference points in the class. Predicted cover comes from ``cover_t1.csv`` when given,
else from the point predictions (denominator = the image's reference point count).
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from collections.abc import Sequence

from .schemas import (
    T1_REFERENCE_COLUMNS,
    SubmissionError,
    _missing_columns,
    raise_if,
    read_csv,
    validate_t1_cover,
    validate_t1_submission,
    with_meta,
)

MISSING = "__missing__"


def _per_class_f1(truth: list[str], pred: list[str], classes: Sequence[str]) -> dict[str, float]:
    tp, fp, fn = Counter(), Counter(), Counter()
    for t, p in zip(truth, pred, strict=True):
        if t == p:
            tp[t] += 1
        else:
            fn[t] += 1
            fp[p] += 1
    out = {}
    for c in classes:
        denom = 2 * tp[c] + fp[c] + fn[c]
        out[c] = 2 * tp[c] / denom if denom else 0.0
    return out


def score_t1(ref_rows, sub_rows, cover_rows=None, classes: Sequence[str] | None = None) -> dict:
    if not ref_rows:
        raise SubmissionError(["reference is empty (placeholder not replaced?)"])
    raise_if(_missing_columns(ref_rows, T1_REFERENCE_COLUMNS))
    ref = {(r["image_id"], r["point_id"]): r["label"] for r in ref_rows}
    raise_if(validate_t1_submission(sub_rows, ref.keys(), classes))
    sub = {(r["image_id"], r["point_id"]): r["pred_class"] for r in sub_rows}

    keys = sorted(ref)
    truth = [ref[k] for k in keys]
    pred = [sub.get(k, MISSING) for k in keys]
    present = sorted(set(truth))
    f1 = _per_class_f1(truth, pred, present)
    cover_classes = list(classes) if classes else present

    by_image: dict[str, list[tuple[str, str]]] = defaultdict(list)
    for (img, _pid), lab in ref.items():
        by_image[img].append((lab, sub.get((img, _pid), MISSING)))
    true_cover = {
        img: {c: sum(1 for t, _ in pts if t == c) / len(pts) for c in cover_classes}
        for img, pts in by_image.items()
    }
    if cover_rows is not None:
        raise_if(validate_t1_cover(cover_rows, cover_classes))
        pred_cover = {r["image_id"]: {c: float(r[c]) for c in cover_classes} for r in cover_rows}
    else:
        pred_cover = {
            img: {c: sum(1 for _, p in pts if p == c) / len(pts) for c in cover_classes}
            for img, pts in by_image.items()
        }
    per_class_err: dict[str, list[float]] = {c: [] for c in cover_classes}
    for img, tc in true_cover.items():
        pc = pred_cover.get(img, {c: 0.0 for c in cover_classes})
        for c in cover_classes:
            per_class_err[c].append(abs(pc[c] - tc[c]) * 100.0)
    all_err = [e for errs in per_class_err.values() for e in errs]
    return {
        "macro_f1": sum(f1.values()) / len(f1),
        "accuracy": sum(t == p for t, p in zip(truth, pred, strict=True)) / len(truth),
        "cover_mae": sum(all_err) / len(all_err),
        "n_points": len(keys),
        "n_images": len(by_image),
        "per_class_f1": f1,
        "cover_mae_per_class": {c: sum(e) / len(e) for c, e in per_class_err.items()},
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--reference", required=True, help="reference_t1.csv (organiser)")
    ap.add_argument("--submission", required=True, help="submission_t1.csv")
    ap.add_argument("--cover", help="optional cover_t1.csv")
    ap.add_argument("--classes", help="classes JSON: restricts valid labels")
    ap.add_argument("--meta", help="submission_meta.json (adds open_only to the output)")
    args = ap.parse_args(argv)
    classes = None
    if args.classes:
        from .classes_io import read_class_names

        classes = read_class_names(args.classes)
    try:
        res = score_t1(
            read_csv(args.reference),
            read_csv(args.submission),
            read_csv(args.cover) if args.cover else None,
            classes,
        )
        res = with_meta(res, args.meta)
    except SubmissionError as exc:
        print(f"INVALID SUBMISSION: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(res, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
