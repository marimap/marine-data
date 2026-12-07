"""Pool plan files (``registry/pool-plans/*.yaml``) and the per-source row cap (r13, plan C).

``source_max_rows`` caps how many live rows a source may keep. The survivors are spread across
``split_group`` (a Seatizen session, a sweet-corals site, ...) instead of taking the head of the
table: groups are visited round-robin in a seeded order, each giving its next row in seeded order,
until the cap is met. Every group therefore ends within one row of every other group that is not
exhausted. Deterministic for a seed, independent of the row order of the input.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from datetime import date
from pathlib import Path
from typing import Any

import yaml

from .select import _hash64

CAP_REASON = "plan_cap_source_rows"
_KNOWN = {
    "name",
    "source_max_rows",
    "excluded_sources",
    "low_visibility_rules",
    "cascade_off_sources",
    "p5",
    "labels",
}
P5_MODES = ("gating", "informational")
FEATURES = ("rms_contrast", "laplacian_var", "saturation_spread")  # scripts/pool_lowvis_features.py


def load_plan(path: Path) -> dict[str, Any]:
    raw = yaml.safe_load(Path(path).read_text()) or {}
    if not isinstance(raw, dict):
        raise ValueError(f"{path}: plan must be a mapping")
    unknown = sorted(set(raw) - _KNOWN)
    if unknown:
        raise ValueError(f"{path}: unknown plan key(s) {unknown}")
    caps = raw.get("source_max_rows") or {}
    if not isinstance(caps, dict):
        raise ValueError(f"{path}: source_max_rows must be a mapping")
    for source, n in caps.items():
        if isinstance(n, bool) or not isinstance(n, int) or n < 1:
            raise ValueError(f"{path}: source_max_rows[{source!r}] must be an integer >= 1")
    barred = raw.get("excluded_sources") or {}
    if not isinstance(barred, dict) or not all(
        isinstance(k, str) and isinstance(v, str) and v.strip() for k, v in barred.items()
    ):
        raise ValueError(f"{path}: excluded_sources must map source id -> excluded_reason")
    off = raw.get("cascade_off_sources") or {}
    if not isinstance(off, dict) or not all(
        isinstance(k, str) and isinstance(v, str) and v.strip() for k, v in off.items()
    ):
        raise ValueError(f"{path}: cascade_off_sources must map source id -> evidence text")
    p5 = raw.get("p5") or {}
    if not isinstance(p5, dict) or set(p5) - {"dropped_reef", "decided_by", "date", "reason"}:
        raise ValueError(f"{path}: p5 takes dropped_reef, decided_by, date, reason")
    if p5.get("dropped_reef", "gating") not in P5_MODES:
        raise ValueError(f"{path}: p5.dropped_reef must be one of {P5_MODES}")
    if p5.get("dropped_reef") == "informational" and not all(
        isinstance(p5.get(k), (str, date)) and str(p5[k]).strip()
        for k in ("decided_by", "date", "reason")
    ):
        raise ValueError(f"{path}: informational p5.dropped_reef needs decided_by, date, reason")
    labels = raw.get("labels")
    if labels not in (None, "none"):
        raise ValueError(f"{path}: labels takes only `none` (a declared-unlabelled pool)")
    rules = raw.get("low_visibility_rules") or {}
    if not isinstance(rules, dict) or not all(
        isinstance(r, dict)
        and r
        and set(r) <= set(FEATURES)
        and all(isinstance(t, (int, float)) and not isinstance(t, bool) for t in r.values())
        for r in rules.values()
    ):
        raise ValueError(
            f"{path}: low_visibility_rules: source -> {{feature: minimum}} ({FEATURES})"
        )
    return {
        "labels": labels,
        "low_visibility_rules": {k: dict(v) for k, v in rules.items()},
        "name": str(raw.get("name", Path(path).stem)),
        "source_max_rows": dict(caps),
        "excluded_sources": dict(barred),
        "cascade_off_sources": dict(off),
        "p5": {k: str(v) for k, v in p5.items()},
    }


def spread_pick(ids: Sequence[str], groups: Sequence[str | None], cap: int, seed: int) -> list[int]:
    """Positions (into ``ids``) of at most ``cap`` rows, spread round-robin across ``groups``."""
    if len(ids) <= cap:
        return list(range(len(ids)))
    by_group: dict[str, list[int]] = {}
    for i, g in enumerate(groups):
        by_group.setdefault(g or "", []).append(i)
    order = sorted(by_group, key=lambda g: (_hash64(seed, "group:" + g), g))
    queues = [
        sorted(by_group[g], key=lambda i: (_hash64(seed, "row:" + str(ids[i])), str(ids[i])))
        for g in order
    ]
    picked: list[int] = []
    depth = 0
    while len(picked) < cap:
        for q in queues:
            if depth < len(q):
                picked.append(q[depth])
                if len(picked) == cap:
                    break
        depth += 1
    return sorted(picked)


def apply_source_row_caps(
    reason: list[str | None],
    source_ids: Sequence[str],
    ids: Sequence[Any],
    groups: Sequence[str | None],
    caps: Mapping[str, int],
    seed: int,
) -> tuple[list[str | None], dict[str, int]]:
    """Return (new reason list, rows cut per source); ``reason`` is not mutated."""
    out = list(reason)
    cut: dict[str, int] = {}
    for source in sorted(caps):
        live = [i for i in range(len(out)) if out[i] is None and source_ids[i] == source]
        keep = {
            live[j]
            for j in spread_pick(
                [str(ids[i]) for i in live], [groups[i] for i in live], caps[source], seed
            )
        }
        for i in live:
            if i not in keep:
                out[i] = CAP_REASON
        cut[source] = len(live) - len(keep)
    return out, cut
