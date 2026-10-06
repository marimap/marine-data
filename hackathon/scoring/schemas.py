"""Submission / reference schemas and validators (stdlib only).

Formats (all UTF-8 CSV with a header row):

* T1 points submission ``submission_t1.csv``: ``image_id,point_id,pred_class``. One row for
  every test point listed in ``test_points.csv`` (same ``image_id`` and ``point_id``).
* T1 optional cover submission ``cover_t1.csv``: ``image_id`` plus one column per class holding
  the predicted cover fraction in [0, 1]. When absent the scorer derives cover from the points.
* T3 submission ``submission_t3.csv``: ``image_id,label,score,x_min,y_min,x_max,y_max``
  (pixel coordinates, origin top-left, ``x_max > x_min``, ``score`` in [0, 1]).
* T4 submission ``selection.csv``: ``image_id,keep[,point_id,relabel]``. See ``validate_selection``.
* References (organiser only): ``reference_t1.csv`` = ``image_id,point_id,x,y,label``;
  ``reference_t3.csv`` = ``image_id,label,x_min,y_min,x_max,y_max`` (a row with an empty label
  marks an image with no objects).
"""

from __future__ import annotations

import csv
import json
import math
from collections.abc import Iterable, Sequence
from pathlib import Path

T1_SUBMISSION_COLUMNS = ("image_id", "point_id", "pred_class")
T3_SUBMISSION_COLUMNS = ("image_id", "label", "score", "x_min", "y_min", "x_max", "y_max")
T1_REFERENCE_COLUMNS = ("image_id", "point_id", "x", "y", "label")
T3_REFERENCE_COLUMNS = ("image_id", "label", "x_min", "y_min", "x_max", "y_max")
SELECTION_COLUMNS = ("image_id", "keep")
MAX_ERRORS = 20


class SubmissionError(ValueError):
    """A submission or reference file broke its schema. ``errors`` lists what, row by row."""

    def __init__(self, errors: Sequence[str]):
        self.errors = list(errors)[:MAX_ERRORS]
        extra = len(errors) - len(self.errors)
        tail = f" (+{extra} more)" if extra > 0 else ""
        super().__init__("; ".join(self.errors) + tail)


def read_csv(path: str | Path) -> list[dict[str, str]]:
    with open(path, newline="", encoding="utf-8-sig") as fh:
        reader = csv.DictReader(fh)
        rows = [{(k or "").strip(): (v or "").strip() for k, v in r.items()} for r in reader]
        rows_cols = [(c or "").strip() for c in (reader.fieldnames or [])]
    if not rows:
        # Keep the header so "missing column" errors still name the columns.
        return _Empty(rows_cols)
    return rows


class _Empty(list):
    """Empty row list that remembers the file's header."""

    def __init__(self, columns: Sequence[str]):
        super().__init__()
        self.columns = list(columns)


def _columns(rows: Sequence[dict[str, str]]) -> set[str]:
    if isinstance(rows, _Empty):
        return set(rows.columns)
    return set(rows[0]) if rows else set()


def _missing_columns(rows, required: Iterable[str]) -> list[str]:
    if not rows and not isinstance(rows, _Empty):
        return []  # an in-memory empty list carries no header to check
    have = _columns(rows)
    miss = [c for c in required if c not in have]
    return [f"missing column(s): {', '.join(miss)}"] if miss else []


def _num(value: str) -> float | None:
    try:
        x = float(value)
    except (TypeError, ValueError):
        return None
    return x if math.isfinite(x) else None


def validate_t1_submission(
    rows,
    reference_keys: Iterable[tuple[str, str]] | None = None,
    classes: Sequence[str] | None = None,
) -> list[str]:
    """Errors for a T1 points submission; ``reference_keys`` = every point to predict."""
    errs = _missing_columns(rows, T1_SUBMISSION_COLUMNS)
    if errs:
        return errs
    seen: set[tuple[str, str]] = set()
    allowed = set(classes) if classes else None
    for i, r in enumerate(rows, start=2):
        key = (r["image_id"], r["point_id"])
        if not key[0] or not key[1]:
            errs.append(f"row {i}: empty image_id or point_id")
        if key in seen:
            errs.append(f"row {i}: duplicate point {key[0]}/{key[1]}")
        seen.add(key)
        if allowed is not None and r["pred_class"] not in allowed:
            errs.append(f"row {i}: unknown class {r['pred_class']!r}")
    if reference_keys is not None:
        want = set(reference_keys)
        missing, extra = want - seen, seen - want
        if missing:
            errs.append(
                f"{len(missing)} test point(s) have no prediction, e.g. {sorted(missing)[0]}"
            )
        if extra:
            errs.append(f"{len(extra)} row(s) are not test points, e.g. {sorted(extra)[0]}")
    return errs


def validate_t1_cover(rows, classes: Sequence[str]) -> list[str]:
    errs = _missing_columns(rows, ("image_id", *classes))
    if errs:
        return errs
    seen: set[str] = set()
    for i, r in enumerate(rows, start=2):
        if r["image_id"] in seen:
            errs.append(f"row {i}: duplicate image {r['image_id']}")
        seen.add(r["image_id"])
        vals = [_num(r[c]) for c in classes]
        if any(v is None or v < 0 or v > 1 for v in vals):
            errs.append(f"row {i}: cover values must be numbers in [0, 1]")
        elif sum(vals) > 1.0 + 1e-6:
            errs.append(f"row {i}: cover values sum to more than 1")
    return errs


def validate_t3_submission(
    rows, image_ids: Iterable[str] | None = None, classes: Sequence[str] | None = None
) -> list[str]:
    errs = _missing_columns(rows, T3_SUBMISSION_COLUMNS)
    if errs:
        return errs
    allowed = set(classes) if classes else None
    known = set(image_ids) if image_ids is not None else None
    for i, r in enumerate(rows, start=2):
        if known is not None and r["image_id"] not in known:
            errs.append(f"row {i}: unknown image_id {r['image_id']!r}")
        if allowed is not None and r["label"] not in allowed:
            errs.append(f"row {i}: unknown label {r['label']!r}")
        s, x0, y0, x1, y1 = (_num(r[c]) for c in ("score", "x_min", "y_min", "x_max", "y_max"))
        if None in (s, x0, y0, x1, y1):
            errs.append(f"row {i}: score and box coordinates must be finite numbers")
            continue
        if not 0.0 <= s <= 1.0:
            errs.append(f"row {i}: score {s} outside [0, 1]")
        if x1 <= x0 or y1 <= y0:
            errs.append(f"row {i}: box must have x_max > x_min and y_max > y_min")
    return errs


def validate_selection(
    rows,
    train_image_ids: Iterable[str] | None = None,
    classes: Sequence[str] | None = None,
    train_points: Iterable[tuple[str, str]] | None = None,
) -> list[str]:
    """T4 ``selection.csv``: ``image_id,keep[,point_id,relabel]``.

    * ``keep`` is 0 or 1. A row with an empty ``point_id`` applies to the whole image; ``keep=0``
      drops the image. Images not listed are kept.
    * A row with a ``point_id`` applies to that one point: ``keep=0`` drops the point, and a
      non-empty ``relabel`` (a class name) replaces its label.
    * Only images/points of the official training split may appear: no new data.
    """
    errs = _missing_columns(rows, SELECTION_COLUMNS)
    if errs:
        return errs
    ids = set(train_image_ids) if train_image_ids is not None else None
    pts = set(train_points) if train_points is not None else None
    allowed = set(classes) if classes else None
    seen: set[tuple[str, str]] = set()
    for i, r in enumerate(rows, start=2):
        img, pid = r["image_id"], r.get("point_id", "")
        if r["keep"] not in ("0", "1"):
            errs.append(f"row {i}: keep must be 0 or 1, got {r['keep']!r}")
        if ids is not None and img not in ids:
            errs.append(f"row {i}: image {img!r} is not in the training split")
        if (img, pid) in seen:
            errs.append(f"row {i}: duplicate selection for {img}/{pid}")
        seen.add((img, pid))
        relabel = r.get("relabel", "")
        if relabel:
            if not pid:
                errs.append(f"row {i}: relabel needs a point_id")
            if allowed is not None and relabel not in allowed:
                errs.append(f"row {i}: unknown class {relabel!r}")
        if pid and pts is not None and (img, pid) not in pts:
            errs.append(f"row {i}: point {img}/{pid} is not in the training split")
    return errs


def raise_if(errors: Sequence[str]) -> None:
    if errors:
        raise SubmissionError(errors)


META_FILE = "submission_meta.json"
FLAVOURS = ("open", "full")


def validate_submission_meta(meta) -> list[str]:
    """``submission_meta.json``: every submission declares what it trained on.

    ``{"training_data": {"configs": ["coral-points"], "flavour": "open"}}``. ``flavour`` is ``open``
    (open-licence repo only) or ``full`` (open + non-commercial repo). Only ``open`` entries are
    marked "open-only" on the leaderboard and eligible for ReefSupport adoption.
    """
    if not isinstance(meta, dict) or not isinstance(meta.get("training_data"), dict):
        return ["submission_meta.json needs a training_data object"]
    td, errs = meta["training_data"], []
    configs = td.get("configs")
    if (
        not isinstance(configs, list)
        or not configs
        or not all(isinstance(c, str) and c for c in configs)
    ):
        errs.append("training_data.configs must be a non-empty list of config names")
    if td.get("flavour") not in FLAVOURS:
        errs.append(
            f"training_data.flavour must be one of {list(FLAVOURS)}, got {td.get('flavour')!r}"
        )
    return errs


def read_submission_meta(path: str | Path) -> dict:
    try:
        meta = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise SubmissionError([f"cannot read {META_FILE}: {exc}"]) from exc
    raise_if(validate_submission_meta(meta))
    return meta


def is_open_only(meta: dict) -> bool:
    return meta["training_data"]["flavour"] == "open"


def with_meta(res: dict, meta_path: str | Path | None) -> dict:
    """Add ``open_only`` (1/0) to a score dict when a meta file is given (validated)."""
    if not meta_path:
        return res
    return {**res, "open_only": int(is_open_only(read_submission_meta(meta_path)))}


def write_submission_meta(out_dir: str | Path, configs: list[str], flavour: str, **extra) -> Path:
    meta = {"training_data": {"configs": list(configs), "flavour": flavour}, **extra}
    raise_if(validate_submission_meta(meta))
    path = Path(out_dir) / META_FILE
    path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return path
