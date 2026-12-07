"""Temporal thinning for fixed-camera sources without GPS (r4).

A rule ``{mode: temporal, min_interval_min: N, key: camera}`` keeps, per camera, the first frame
and then each next frame at least N minutes after the previously kept one (greedy, in (time, id)
order: deterministic and seed-independent). Capture time comes from the row's ``datetime`` column
(ISO ``YYYY-MM-DD[ T]HH:MM:SS``), else from the file name ``..__YYYY-MM-DD__HH-MM-SS..`` (DEAC /
Belize naming, e.g. ``ARH/ARH__2018-03-17__07-46-07(1).JPG``). Rows with neither get
``no_capture_time``. Naive timestamps are compared as-is (one camera, one clock)."""

from __future__ import annotations

import re
from collections.abc import Sequence
from datetime import datetime

_NAME_RE = re.compile(r"(\d{4})-(\d\d)-(\d\d)__(\d\d)-(\d\d)-(\d\d)")


def parse_capture_time(item_id: str, stamp: object = None) -> datetime | None:
    """Capture time of a row, or None when neither the datetime column nor the name carries one."""
    if isinstance(stamp, datetime):
        return stamp
    if stamp:
        try:
            return datetime.fromisoformat(str(stamp).strip())
        except ValueError:
            pass
    m = _NAME_RE.search(str(item_id))
    if m:
        try:
            return datetime(*(int(g) for g in m.groups()))
        except ValueError:
            return None
    return None


def camera_key(item_id: str, split_group: str | None) -> str:
    """File-name prefix before ``__`` (zip member basename); falls back to the split group."""
    base = str(item_id).split("#")[-1].rsplit("/", 1)[-1]
    if "__" in base:
        return base.split("__", 1)[0]
    return split_group or ""


def thin_temporal(
    ids: Sequence[str],
    keys: Sequence[str],
    times: Sequence[datetime | None],
    min_interval_min: float,
) -> list[str | None]:
    """Per-row reason: None (kept), ``thin_temporal`` or ``no_capture_time``."""
    if min_interval_min <= 0:
        raise ValueError("min_interval_min must be > 0")
    out: list[str | None] = [None] * len(ids)
    by_key: dict[str, list[int]] = {}
    for i, t in enumerate(times):
        if t is None:
            out[i] = "no_capture_time"
        else:
            by_key.setdefault(keys[i], []).append(i)
    gap = min_interval_min * 60.0
    for idx in by_key.values():
        idx.sort(key=lambda i: (times[i], str(ids[i])))
        last: datetime | None = None
        for i in idx:
            t = times[i]
            if last is None or (t - last).total_seconds() >= gap:  # type: ignore[operator]
                last = t
            else:
                out[i] = "thin_temporal"
    return out
