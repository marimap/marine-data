"""Codabench scoring program for all three ReefSupport hackathon tasks (T1, T3, T4).

Layout Codabench provides: ``<input>/res`` (the unzipped submission), ``<input>/ref`` (this task's
reference_data folder), ``<output>`` (we write ``scores.json``). The task is read from
``ref/track.txt`` (T1 | T3 | T4). ``scoring/`` (copied in by make_bundle.sh) is stdlib + numpy only.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

from scoring.classes_io import read_class_names
from scoring.schemas import (
    META_FILE,
    SubmissionError,
    is_open_only,
    read_csv,
    read_submission_meta,
    validate_selection,
)
from scoring.score_t1 import score_t1
from scoring.score_t3 import score_t3


def _find(res: Path, name: str) -> Path | None:
    hits = sorted(p for p in res.rglob(name) if "__MACOSX" not in p.parts)
    return hits[0] if hits else None


def _need(res: Path, name: str) -> Path:
    path = _find(res, name)
    if path is None:
        raise SubmissionError([f"submission zip must contain {name}"])
    return path


def _classes(ref: Path) -> list[str] | None:
    path = ref / "classes.json"
    if not path.exists():
        return None
    try:
        return read_class_names(path)
    except ValueError as exc:
        raise SubmissionError([f"reference classes.json is a placeholder: {exc}"]) from exc


def score_track(track: str, res: Path, ref: Path) -> dict:
    classes = _classes(ref)
    reference = read_csv(ref / "reference.csv")
    if track == "T1":
        cover = _find(res, "cover_t1.csv")
        out = score_t1(
            reference,
            read_csv(_need(res, "submission_t1.csv")),
            read_csv(cover) if cover else None,
            classes,
        )
        return {k: out[k] for k in ("macro_f1", "cover_mae", "accuracy")}
    if track == "T3":
        out = score_t3(reference, read_csv(_need(res, "submission_t3.csv")), classes)
        return {k: out[k] for k in ("map50", "count_mae")}
    if track == "T4":
        # Training the fixed model needs compute a scoring worker does not have: the organiser runs
        # starter/t4_train_fixed.py per team. Here the selection is validated and summarised; a
        # predictions.csv, if the organiser attaches one, is scored exactly like T1.
        sel = read_csv(_need(res, "selection.csv"))
        ids_file = ref / "train_image_ids.txt"
        ids = (
            {ln.strip() for ln in ids_file.read_text().splitlines() if ln.strip()}
            if ids_file.exists()
            else None
        )
        errs = validate_selection(sel, ids, classes)
        if errs:
            raise SubmissionError(errs)
        scores = {
            "valid": 1,
            "n_dropped_images": sum(1 for r in sel if not r.get("point_id") and r["keep"] == "0"),
            "n_dropped_points": sum(1 for r in sel if r.get("point_id") and r["keep"] == "0"),
            "n_relabelled": sum(1 for r in sel if r.get("relabel")),
        }
        preds = _find(res, "predictions.csv")
        if preds:
            scores["macro_f1"] = score_t1(reference, read_csv(preds), None, classes)["macro_f1"]
        return scores
    raise SubmissionError([f"unknown track {track!r} in ref/track.txt"])


def main(argv: list[str]) -> int:
    inp = Path(argv[1]) if len(argv) > 1 else Path("/app/input")
    out = Path(argv[2]) if len(argv) > 2 else Path("/app/output")
    out.mkdir(parents=True, exist_ok=True)
    ref = inp / "ref"
    try:
        track = (ref / "track.txt").read_text().strip().upper()
        scores = score_track(track, inp / "res", ref)
        meta = read_submission_meta(_need(inp / "res", META_FILE))
        scores = {**scores, "open_only": int(is_open_only(meta))}
    except SubmissionError as exc:
        print(f"INVALID SUBMISSION: {exc}", file=sys.stderr)
        return 1
    (out / "scores.json").write_text(json.dumps(scores, indent=2))
    print(json.dumps(scores))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
