"""scripts/pool_restore_cascade.py: cascade-off rows re-enter dedup, decon and privacy (r25)."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np

SPEC = importlib.util.spec_from_file_location(
    "pool_restore_cascade",
    Path(__file__).resolve().parents[1] / "scripts" / "pool_restore_cascade.py",
)
mod = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(mod)


def _row(sha: str, source: str, reason: str | None = None) -> dict:
    return {
        "image_sha256": sha,
        "source_id": source,
        "status": "fetched",
        "image_path": f"{sha}.jpg",
        "excluded_reason": reason,
        "dup_cluster_id": f"dc-{sha}" if not (reason or "").startswith("cascade") else None,
        "curation_reasons": ["cascade_pass"],
    }


def _unit(*v: float) -> np.ndarray:
    a = np.array(v, np.float32)
    return a / np.linalg.norm(a)


def test_restore_dedup_decon_and_untouched_sources() -> None:
    rows = [
        _row("a0", "ncrmp"),
        _row("b1", "ncrmp", "cascade:blurry"),  # near-duplicate of a0 -> dup
        _row("b2", "ncrmp", "cascade:near_empty"),  # new -> survives
        _row("b3", "ncrmp", "cascade:blurry"),  # near-duplicate of b2 -> dup of the restored row
        _row("b4", "ncrmp", "cascade:blurry"),  # eval image look-alike -> decon
        _row("s1", "seatizen", "cascade:blurry"),  # cascade stays on: untouched
        _row("c9", "ncrmp", "cap_source"),
    ]
    emb = np.zeros((len(rows), 3), np.float32)
    emb[0] = _unit(1, 0, 0)
    emb[6] = _unit(0, 0, 1)
    new_emb = {
        "b1.jpg": _unit(1, 0.01, 0),
        "b2.jpg": _unit(0, 1, 0),
        "b3.jpg": _unit(0, 1, 0.01),
        "b4.jpg": _unit(1, 1, 1),
    }

    def embed(paths):  # type: ignore[no-untyped-def]
        return np.stack([new_emb[p.name] for p in paths])

    out, emb2, stats = mod.restore(
        rows,
        emb,
        ["ncrmp"],
        Path("."),
        embed,
        0.9,
        np.stack([_unit(1, 1, 1)]),
        ["eval-1.png"],
        0.9,
    )
    why = {r["image_sha256"]: r["excluded_reason"] for r in out}
    assert why["a0"] is None and why["c9"] is None  # cap mark cleared (caps re-applied after)
    assert why["b1"] == "dup:dc-a0" and why["b3"].startswith("dup:dc-")
    assert why["b2"] is None and why["b4"].startswith("decon: near-duplicate of eval/test eval-1")
    assert why["s1"] == "cascade:blurry"
    assert dict(stats["ncrmp"]) == {"restored": 4, "dup": 2, "decon": 1}
    assert emb2[1].any() and not emb2[5].any() and not emb.any(axis=1)[1]  # input not mutated
    assert out[2]["curation_reasons"] == ["cascade_off"]
    assert rows[1]["excluded_reason"] == "cascade:blurry"


def test_no_cascade_rows_is_a_noop() -> None:
    rows = [_row("a0", "ncrmp")]
    out, _emb, stats = mod.restore(
        rows, np.zeros((1, 3), np.float32), ["ncrmp"], Path("."), None, 0.9,
        np.zeros((0, 3), np.float32), [], 0.9,
    )  # fmt: skip
    assert out == rows and not stats["ncrmp"]
