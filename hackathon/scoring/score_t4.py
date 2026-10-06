"""T4 metric: the T1 metric of the FIXED model trained on the team's ``selection.csv``.

Teams do not run the scorer. The organiser trains ``starter/t4_train_fixed.py`` once per team on
the team's selection, predicts the hidden T1 test points (same ``submission_t1.csv`` format), and
runs this module: ``selection.csv`` is validated, then the predictions are scored exactly as T1
(macro-F1 and cover MAE over HC and SC points only, label -1 ignored).
"""

from __future__ import annotations

import argparse
import json
import sys

from .classes_io import read_class_names
from .schemas import SubmissionError, raise_if, read_csv, validate_selection, with_meta
from .score_t1 import SCORED_T1, score_t1


def score_t4(
    ref_rows,
    pred_rows,
    selection_rows=None,
    train_image_ids=None,
    classes=None,
    scored=SCORED_T1,
) -> dict:
    if selection_rows is not None:
        raise_if(validate_selection(selection_rows, train_image_ids, classes))
    return score_t1(ref_rows, pred_rows, None, classes, scored)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--reference", required=True, help="reference_t1.csv (organiser)")
    ap.add_argument(
        "--predictions", required=True, help="fixed-model predictions, T1 points format"
    )
    ap.add_argument("--selection", help="the team's selection.csv (validated if given)")
    ap.add_argument("--train-image-ids", help="text file, one training image_id per line")
    ap.add_argument("--classes", help="classes JSON")
    ap.add_argument("--meta", help="submission_meta.json (adds open_only to the output)")
    args = ap.parse_args(argv)
    classes = read_class_names(args.classes) if args.classes else None
    ids = None
    if args.train_image_ids:
        with open(args.train_image_ids, encoding="utf-8") as fh:
            ids = {ln.strip() for ln in fh if ln.strip()}
    try:
        res = score_t4(
            read_csv(args.reference),
            read_csv(args.predictions),
            read_csv(args.selection) if args.selection else None,
            ids,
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
