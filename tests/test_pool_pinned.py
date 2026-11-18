"""Pinned caps and pinned dedup for extend releases. Offline."""

from __future__ import annotations

from collections import Counter

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from marinedata.gates.pool_caps import PoolCapError, apply_caps, retained
from marinedata.gates.pool_config import PoolConfig
from marinedata.pool_pinned import PinnedReferenceError, pinned_dedup, pinned_reference

# ------------------------------------------------------------------------------ caps


def _crow(sha: str, source: str, region: str) -> dict:
    return {"image_sha256": sha, "source_id": source, "region": region}


def _grid(pinned_n: int, new_n: int) -> tuple[list[dict], set[str]]:
    rows, pinned = [], set()
    for i in range(pinned_n):
        rows += [_crow(f"old-{s}-{i}", s, f"r{i % 3}") for s in ("a", "b", "c")]
    pinned = {r["image_sha256"] for r in rows}
    rows += [_crow(f"new-a-{i}", "a", f"r{i % 3}") for i in range(new_n)]
    return rows, pinned


def test_pinned_rows_are_never_trimmed_and_only_new_rows_go() -> None:
    rows, pinned = _grid(9, 20)
    out = apply_caps(rows, PoolConfig(), pinned=pinned)
    assert all(retained(r) for r in out if r["image_sha256"] in pinned)
    live = [r for r in out if retained(r)]
    src = Counter(r["source_id"] for r in live)
    assert src["a"] <= 0.40 * len(live) + 1e-9 and 9 <= src["a"] < 29  # new "a" rows trimmed
    assert max(Counter(r["region"] for r in live).values()) <= 0.35 * len(live) + 1e-9
    assert [r["image_sha256"] for r in out] == [r["image_sha256"] for r in rows]


def test_pinned_caps_keep_the_released_choice_when_unpinned_run_differs() -> None:
    rows, pinned = _grid(9, 20)
    unpinned = apply_caps(rows, PoolConfig())
    pinned_run = apply_caps(rows, PoolConfig(), pinned=pinned)
    assert sum(retained(r) for r in unpinned if r["image_sha256"] in pinned) <= 27
    assert sum(retained(r) for r in pinned_run if r["image_sha256"] in pinned) == 27


def test_caps_that_cannot_hold_with_pinned_rows_alone_raise_clearly() -> None:
    rows = [_crow(f"a{i}", "a", f"r{i % 3}") for i in range(30)]
    rows += [_crow(f"b{i}", "b", f"r{i % 3}") for i in range(5)]
    rows += [_crow(f"c{i}", "c", f"r{i % 3}") for i in range(5)]
    pinned = {r["image_sha256"] for r in rows}
    with pytest.raises(PoolCapError, match=r"source_id='a'.*40 pinned \(never trimmed\)"):
        apply_caps(rows, PoolConfig(), pinned=pinned)
    apply_caps(rows[:], PoolConfig())  # unpinned, the same rows are trimmed instead


# ----------------------------------------------------------------------------- dedup


def _unit(*v: float) -> np.ndarray:
    a = np.asarray(v, np.float32)
    return a / np.linalg.norm(a)


def _write_pool(d, embs: np.ndarray, kept: list[bool]) -> None:
    d.mkdir(parents=True, exist_ok=True)
    table = pa.table(
        {
            "image_sha256": [f"old{i}" for i in range(len(kept))],
            "excluded_reason": [None if k else "dup" for k in kept],
        }
    )
    pq.write_table(table, d / "pool.parquet")
    np.save(d / "pool-emb.npy", embs)


def _new_row(sha: str) -> dict:
    return {
        "id": sha,
        "image_sha256": sha,
        "source_id": "imos-auv",
        "status": "fetched",
        "excluded_reason": None,
        "image_path": f"images/{sha}.jpg",
        "curation_reasons": [],
    }


def _embed(vecs: dict[str, np.ndarray]):
    return lambda paths: np.stack([vecs[p.stem] for p in paths])


def test_reference_is_the_kept_rows_plus_earlier_tranche_rows(tmp_path) -> None:
    embs = np.stack([_unit(1, 0, 0), _unit(0, 1, 0), _unit(0, 0, 1)])
    _write_pool(tmp_path, embs, [True, False, True])
    extra = np.stack([_unit(1, 1, 0)])
    ref, shas = pinned_reference(tmp_path, [extra])
    assert ref.shape == (3, 3) and shas == {"old0", "old2"}


def test_row_count_mismatch_between_table_and_embeddings_raises(tmp_path) -> None:
    _write_pool(tmp_path, np.stack([_unit(1, 0), _unit(0, 1)]), [True, True, True])
    with pytest.raises(PinnedReferenceError, match=r"3 rows, pool-emb\.npy 2"):
        pinned_reference(tmp_path)


def test_a_new_row_chaining_two_released_rows_drops_only_itself(tmp_path) -> None:
    # two released rows far apart (cos 0); the bridge is within 0.75 of both
    r1, r2 = _unit(1, 0, 0), _unit(0, 1, 0)
    bridge = _unit(1, 1, 0)
    _write_pool(tmp_path / "pool", np.stack([r1, r2]), [True, True])
    ref, shas = pinned_reference(tmp_path / "pool")
    vecs = {"bridge": bridge, "far": _unit(0, 0, 1)}
    rows = [_new_row("bridge"), _new_row("far")]
    out, emb, _n = pinned_dedup(rows, tmp_path, _embed(vecs), [], ref, 0.70)
    by = {r["image_sha256"]: r["excluded_reason"] for r in out}
    assert by["bridge"] == "dup_pool" and by["far"] is None
    assert {r["image_sha256"] for r in out}.isdisjoint(shas)  # no released row is in the output
    assert emb.shape == (2, 3)


def test_a_new_near_duplicate_of_a_released_or_earlier_tranche_row_is_dropped(tmp_path) -> None:
    _write_pool(tmp_path / "pool", np.stack([_unit(1, 0, 0)]), [True])
    earlier = np.stack([_unit(0, 1, 0)])
    ref, _ = pinned_reference(tmp_path / "pool", [earlier])
    vecs = {
        "near-released": _unit(1, 0.05, 0),
        "near-earlier": _unit(0.05, 1, 0),
        "twin-a": _unit(0, 0, 1),
        "twin-b": _unit(0, 0.02, 1),
        "fresh": _unit(1, 1, 1),
    }
    rows = [_new_row(k) for k in vecs]
    out, _emb, _n = pinned_dedup(rows, tmp_path, _embed(vecs), [], ref, 0.90)
    by = {r["image_sha256"]: r["excluded_reason"] for r in out}
    assert by["near-released"] == "dup_pool" and by["near-earlier"] == "dup_pool"
    assert by["fresh"] is None
    assert sorted(v is None for k, v in by.items() if k.startswith("twin")) == [False, True]


def test_a_new_row_near_an_old_stub_row_is_dropped_from_stored_embeddings(tmp_path) -> None:
    # the old row has no bytes anywhere (a stub): only pool-emb.npy can speak for it
    old = _unit(1, 0, 0)
    _write_pool(tmp_path / "pool", np.stack([old]), [True])
    ref, shas = pinned_reference(tmp_path / "pool")
    vecs = {"near-old": _unit(1, 0.05, 0), "far": _unit(0, 0, 1)}
    out, _emb, _n = pinned_dedup([_new_row(k) for k in vecs], tmp_path, _embed(vecs), [], ref, 0.9)
    by = {r["image_sha256"]: r["excluded_reason"] for r in out}
    assert by == {"near-old": "dup_pool", "far": None}  # the new row goes, nothing raises
    assert shas == {"old0"} and len(ref) == 1  # the old row stays in the reference, untouched


def test_embeddings_cannot_be_aligned_when_a_sha_repeats(tmp_path) -> None:
    tmp_path.mkdir(exist_ok=True)
    pq.write_table(
        pa.table({"image_sha256": ["a", "a"], "excluded_reason": [None, None]}),
        tmp_path / "pool.parquet",
    )
    np.save(tmp_path / "pool-emb.npy", np.stack([_unit(1, 0), _unit(0, 1)]))
    with pytest.raises(PinnedReferenceError, match="not unique"):
        pinned_reference(tmp_path)
