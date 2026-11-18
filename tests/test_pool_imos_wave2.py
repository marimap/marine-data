"""IMOS wave-2 runner: rank window, row-count guards, fetch/chain split. Offline."""

from __future__ import annotations

import json
from dataclasses import asdict

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from marinedata import pool_imos_wave_run as wr
from marinedata.pool_imos_manifest import Frame
from marinedata.pool_pinned import PinnedReferenceError


def _manifest(d, n: int) -> list[Frame]:
    frames = [
        Frame(f"k/{i:06d}.jpg", 1000 + i, "camp", "dive", None, "subsample20", "cam")
        for i in range(n)
    ]
    rows = [{"rank": i, **asdict(f), "region": "GBR/Aus"} for i, f in enumerate(frames)]
    pq.write_table(pa.Table.from_pylist(rows), d / "manifest.parquet")
    return frames


def test_wave2_covers_ranks_from_40000_only() -> None:
    assert wr.WAVE2_START == 40_000 and wr.WAVE2_FRAMES == 61_668


def test_wave_frames_window_and_row_count_guard(tmp_path) -> None:
    frames = _manifest(tmp_path, 25)
    got = wr.wave_frames(tmp_path, 10, None, 15)
    assert [f.key for f in got] == [f.key for f in frames[10:]]
    with pytest.raises(wr.WaveError, match="15 frames, expected 61668"):
        wr.wave_frames(tmp_path, 10, None, wr.WAVE2_FRAMES)


def test_fetch_stage_is_limited_resumable_and_network_only(tmp_path, monkeypatch) -> None:
    frames = _manifest(tmp_path, 12)[5:]
    seen = []

    def fake(client, fr, out, spec, min_free, log, **kw):
        seen.append(len(fr))
        return [{"id": f.key, "status": "fetched"} for f in fr]

    class Client:
        requests, wire_bytes = 3, 9

    monkeypatch.setattr(wr, "fetch_ranked", fake)
    rows = wr.fetch_wave(tmp_path / "wave", frames, client=Client(), limit=3)
    assert seen == [3] and len(rows) == 3
    timing = json.loads((tmp_path / "wave/fetch-timing.json").read_text())
    assert timing[0]["requests"] == 3


def test_chain_refuses_an_incomplete_fetch_log_without_network(tmp_path) -> None:
    frames = _manifest(tmp_path, 6)
    wave = tmp_path / "wave"
    wave.mkdir()
    (wave / "fetch-status.jsonl").write_text(
        "\n".join(json.dumps({"id": f.key, "status": "fetched"}) for f in frames[:4])
    )
    assert len(wr.logged_rows(wave, frames[:4])) == 4
    with pytest.raises(wr.WaveError, match="2 of 6 frames are not fetched yet"):
        wr.chain_wave(wave, tmp_path, frames, tmp_path)


def test_chain_refuses_a_reference_whose_rows_do_not_match(tmp_path) -> None:
    frames = _manifest(tmp_path, 2)
    wave, ref = tmp_path / "wave", tmp_path / "ref"
    wave.mkdir()
    ref.mkdir()
    rows = [
        {"id": f.key, "status": "fetched", "campaign": "SolitaryIs", "excluded_reason": None}
        for f in frames
    ]
    (wave / "fetch-status.jsonl").write_text("\n".join(json.dumps(r) for r in rows))
    pq.write_table(
        pa.table({"image_sha256": ["a", "b", "c"], "excluded_reason": [None] * 3}),
        ref / "pool.parquet",
    )
    np.save(ref / "pool-emb.npy", np.zeros((2, 4), np.float32))
    with pytest.raises(PinnedReferenceError, match="3 rows, pool-emb"):
        wr.chain_wave(wave, tmp_path, frames, ref)
