"""v1.5.0 allotments: interim builds must not let tranche order decide who wins a binding cap.

The final release is projected first (pinned rows + the tranches' known or expected rows), the
40 % / 35 % caps are applied to that projection with :func:`~marinedata.gates.pool_caps.apply_caps`
(plan scenario E method) and each source / region gets an allotment from it:

* a value the caps trim in the projection is *binding*; its allotment is what the caps leave it;
* any other value may grow up to its share of the projected total;
* an allotment is never below the rows already pinned.

A tranche is then admitted only up to the allotments (:func:`apply_allotments`); candidates over
an allotment get ``allotment_source`` / ``allotment_region`` and stay unselected (their images stay
on disk for the next release). Allotments are recomputed at each tranche from the then known
numbers."""

from __future__ import annotations

import hashlib
import json
import math
from collections import Counter
from collections.abc import Collection, Mapping, Sequence
from pathlib import Path
from typing import Any

from .gates.pool_caps import apply_caps, retained
from .gates.pool_config import PoolConfig

ALLOT_SOURCE, ALLOT_REGION = "allotment_source", "allotment_region"


def _tally(rows: Sequence[Mapping[str, Any]], column: str) -> Counter[str]:
    return Counter(str(r[column]) for r in rows if retained(r))


def project_allotments(
    pinned_rows: Sequence[Mapping[str, Any]],
    expected: Mapping[tuple[str, str], int],
    cfg: PoolConfig | None = None,
) -> dict[str, Any]:
    """Allotments for a final set = ``pinned_rows`` (retained, never trimmed) + ``expected``
    candidate counts per ``(source_id, region)``. Returns a JSON-able document."""
    cfg = cfg or PoolConfig()
    pins = [dict(r, excluded_reason=None) for r in pinned_rows if retained(r)]
    pin_shas = frozenset(r["image_sha256"] for r in pins)
    synth = [
        {
            "image_sha256": hashlib.sha256(f"proj:{s}:{g}:{i}".encode()).hexdigest(),
            "source_id": s,
            "region": g,
            "excluded_reason": None,
        }
        for (s, g), n in sorted(expected.items())
        for i in range(int(n))
    ]
    after = apply_caps([*pins, *synth], cfg, pin_shas)
    total = sum(1 for r in after if retained(r))
    doc: dict[str, Any] = {"projected_total": total, "pinned_total": len(pins)}
    for key, column, share in (
        ("source", "source_id", cfg.max_source_share),
        ("region", "region", cfg.max_region_share),
    ):
        proj, cand, pin = (
            _tally(after, column),
            _tally([*pins, *synth], column),
            _tally(pins, column),
        )
        limit = math.floor(share * total + 1e-9)
        table = {}
        for value in sorted(set(cand) | set(pin)):
            binding = proj[value] < cand[value]
            allotted = proj[value] if binding else max(limit, proj[value])
            table[value] = {
                "pinned": pin[value],
                "candidates": cand[value],
                "projected": proj[value],
                "binding": binding,
                "allotted": max(allotted, pin[value]),
            }
        doc[key] = table
    return doc


def _rank(seed: int, row: Mapping[str, Any]) -> str:
    return hashlib.sha256(f"{seed}:allot:{row['image_sha256']}".encode()).hexdigest()


def apply_allotments(
    rows: Sequence[Mapping[str, Any]],
    allotments: Mapping[str, Any],
    pinned: Collection[str] = (),
    seed: int = 0,
) -> list[dict[str, Any]]:
    """Admit unpinned retained rows in seeded-hash order while both the row's source and region
    stay within their allotment (pinned rows count first and are never trimmed). Rows over an
    allotment keep every field and gain ``allotment_source`` / ``allotment_region``."""
    pin = frozenset(pinned)
    out = [dict(r) for r in rows]
    used_s: Counter[str] = Counter()
    used_g: Counter[str] = Counter()
    for r in out:
        if retained(r) and r["image_sha256"] in pin:
            used_s[str(r["source_id"])] += 1
            used_g[str(r["region"])] += 1
    cap_s = {k: v["allotted"] for k, v in allotments.get("source", {}).items()}
    cap_g = {k: v["allotted"] for k, v in allotments.get("region", {}).items()}
    todo = sorted(
        (i for i, r in enumerate(out) if retained(r) and r["image_sha256"] not in pin),
        key=lambda i: _rank(seed, out[i]),
    )
    for i in todo:
        s, g = str(out[i]["source_id"]), str(out[i]["region"])
        if s in cap_s and used_s[s] >= cap_s[s]:
            out[i]["excluded_reason"] = ALLOT_SOURCE
        elif g in cap_g and used_g[g] >= cap_g[g]:
            out[i]["excluded_reason"] = ALLOT_REGION
        else:
            used_s[s] += 1
            used_g[g] += 1
    return out


def write_allotments(path: Path, doc: Mapping[str, Any]) -> None:
    Path(path).write_text(json.dumps(doc, indent=1, sort_keys=True))


def read_allotments(path: Path) -> dict[str, Any]:
    return json.loads(Path(path).read_text())
