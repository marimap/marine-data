"""Apply a T4 ``selection.csv`` to the T1 training points (the schema is in ``scoring.schemas``)."""

from __future__ import annotations


def apply_selection(points: dict[str, list[tuple]], selection_rows) -> dict[str, list[tuple]]:
    """Return a new points mapping with dropped images/points removed and relabels applied.

    Unlisted images and points are kept. Input is not mutated.
    """
    drop_images = {
        r["image_id"] for r in selection_rows if not r.get("point_id") and r["keep"] == "0"
    }
    drop_points = {
        (r["image_id"], r["point_id"])
        for r in selection_rows
        if r.get("point_id") and r["keep"] == "0"
    }
    relabel = {
        (r["image_id"], r["point_id"]): r["relabel"]
        for r in selection_rows
        if r.get("point_id") and r.get("relabel") and r["keep"] != "0"
    }
    out: dict[str, list[tuple]] = {}
    for img, pts in points.items():
        if img in drop_images:
            continue
        kept = [
            (pid, x, y, relabel.get((img, pid), label))
            for pid, x, y, label in pts
            if (img, pid) not in drop_points
        ]
        if kept:
            out[img] = kept
    return out
