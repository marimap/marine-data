"""pool assemble: pinned SSCD weights, the embedder-driven dedup/decon, and the privacy stage
(models mocked; no network, no weights)."""

from __future__ import annotations

import hashlib
import io
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from PIL import Image

from marinedata import pool_embed
from marinedata.pool_embed import SSCDWeightsError, sscd_embed_fn, verify_sscd_weights
from marinedata.pool_privacy import (
    FACE_IDENTIFIABLE,
    apply_privacy,
    classify,
    run_privacy_stage,
    write_scan_shards,
)
from marinedata.pool_stages import run_dedup_decon


def _row(i: int, **kw):
    base = {
        "id": str(i), "image_sha256": hashlib.sha256(str(i).encode()).hexdigest(),
        "status": "fetched", "source_id": "s",
        "excluded_reason": None, "image_path": f"images/{i}.png", "privacy_flag": None,
        "curation_reasons": [], "dup_cluster_id": None,
    }  # fmt: skip
    return {**base, **kw}


def _pool(tmp_path: Path, n: int) -> Path:
    (tmp_path / "images").mkdir()
    for i in range(n):
        buf = io.BytesIO()
        Image.new("RGB", (16, 16), (i * 20, 0, 0)).save(buf, "PNG")
        (tmp_path / "images" / f"{i}.png").write_bytes(buf.getvalue())
    return tmp_path


def test_sscd_weights_missing_or_wrong_hash_raise(tmp_path, monkeypatch):
    with pytest.raises(SSCDWeightsError, match="not found"):
        verify_sscd_weights(tmp_path / "nope.pt")
    f = tmp_path / "w.pt"
    f.write_bytes(b"not the weights")
    with pytest.raises(SSCDWeightsError, match="!= pinned"):
        verify_sscd_weights(f)
    monkeypatch.setattr(pool_embed, "SSCD_SHA256", hashlib.sha256(b"not the weights").hexdigest())
    assert verify_sscd_weights(f) == f


class _FakeEmbedder:
    def embed_keys(self, keys, load, cache=None, threads=8, progress=None):
        arrays = [load(k) for k in keys]  # exercises the real decode + prepare
        assert arrays[0].shape == (3, 288, 288)
        # image 0 and 1 are the "same" vector, image 2 is orthogonal
        vec = {"0": [1, 0, 0], "1": [1, 0, 0], "2": [0, 1, 0], "3": [0, 0, 1]}
        out = np.array([vec[Path(k).stem] for k in keys], np.float32)
        return out


def test_dedup_decon_uses_embedder_and_its_thresholds(tmp_path):
    pool = _pool(tmp_path, 4)
    embed = sscd_embed_fn("unused", embedder=_FakeEmbedder())
    rows = [_row(i) for i in range(3)]
    out, e_pool, e_eval, flags = run_dedup_decon(rows, pool, "exact", [], embed, 0.75, 0.75)
    assert e_pool.shape == (3, 3) and e_eval.shape == (0, 3) and flags == 0
    assert out[0]["excluded_reason"] is None
    assert out[1]["excluded_reason"] == f"dup:{out[1]['dup_cluster_id']}"
    assert out[2]["excluded_reason"] is None
    assert rows[1]["excluded_reason"] is None  # inputs are not mutated
    ev = pool / "eval.png"
    ev.write_bytes((pool / "images/2.png").read_bytes())
    ev2 = pool / "3.png"  # stem 3 -> orthogonal to every pool row
    ev2.write_bytes(ev.read_bytes())
    out2, _, _, flags2 = run_dedup_decon(rows, pool, "exact", [ev2], embed, 0.75, 0.75)
    assert flags2 == 0 and out2[2]["excluded_reason"] is None


def test_classify_bands():
    assert (
        classify({"face_identifiable": True, "face_boxes": [], "person_boxes": []})
        == FACE_IDENTIFIABLE
    )
    assert classify({"face_boxes": [{"score": 0.9}], "person_boxes": []}) == FACE_IDENTIFIABLE
    assert classify({"face_boxes": [{"score": 0.7}], "person_boxes": []}) == "possible_face"
    assert (
        classify({"face_boxes": [{"score": 0.2}], "person_boxes": [{"score": 0.9}]})
        == "person_present"
    )
    assert classify({"face_boxes": [], "person_boxes": []}) is None


def test_apply_privacy_excludes_faces_keeps_people_and_never_drops():
    rows = [_row(i) for i in range(5)] + [_row(5, status="failed")]
    recs = {
        _row(0)["image_sha256"]: {"face_identifiable": True, "face_boxes": [{"score": 0.95}]},
        _row(1)["image_sha256"]: {"face_boxes": [], "person_boxes": [{"score": 0.8}]},
        _row(2)["image_sha256"]: {"face_boxes": [], "person_boxes": []},
        _row(3)["image_sha256"]: {"face_boxes": [], "person_boxes": []},
    }  # row 4 is unscanned (decode error); row 5 never fetched
    out, scanned = apply_privacy(rows, recs, exclude_person=False)
    assert len(out) == 6 and scanned == 4
    assert [r["excluded_reason"] for r in out] == ["privacy_face", None, None, None, None, None]
    assert out[1]["privacy_flag"] == "person_present" and out[4]["privacy_flag"] is None
    out2, _ = apply_privacy(rows, recs, exclude_person=True)
    assert out2[1]["excluded_reason"] == "privacy_person"
    assert rows[0]["excluded_reason"] is None  # inputs not mutated


def test_apply_privacy_does_not_count_or_overwrite_already_excluded_rows():
    rows = [_row(0, excluded_reason="dup:x")]
    recs = {rows[0]["image_sha256"]: {"face_identifiable": True, "face_boxes": []}}
    out, scanned = apply_privacy(rows, recs, False)
    assert scanned == 0 and out[0]["excluded_reason"] == "dup:x"


def test_run_privacy_stage_scans_only_live_rows_via_shards(tmp_path):
    pool = _pool(tmp_path, 3)
    rows = [_row(0), _row(1, excluded_reason="dup:a"), _row(2)]
    seen: dict = {}

    def fake_scan(parquet_paths, output_path, face_weights, person_weights):
        shas = [
            s for p in parquet_paths for s in pq.read_table(p).column("image_sha256").to_pylist()
        ]
        seen["shas"] = shas
        table = pa.table({
            "image_sha256": shas,
            "face_identifiable": [s == rows[0]["image_sha256"] for s in shas],
            "face_boxes": [[{"score": 0.9}] if s == rows[0]["image_sha256"] else [] for s in shas],
            "person_boxes": [[] for _ in shas],
        })  # fmt: skip
        pq.write_table(table, output_path)
        return type("S", (), {"decode_errors": 0})()

    out, scanned, summary = run_privacy_stage(
        rows, pool, Path("f.onnx"), None, False, scan_fn=fake_scan
    )
    assert seen["shas"] == sorted([rows[0]["image_sha256"], rows[2]["image_sha256"]])
    assert scanned == 2 and out[0]["excluded_reason"] == "privacy_face"
    assert out[1]["excluded_reason"] == "dup:a" and out[2]["excluded_reason"] is None
    assert summary["per_source"]["s"]["face_identifiable"] == 1
    assert not list(pool.glob("pool-privacy-*"))  # temp shards removed


def test_write_scan_shards_roundtrip(tmp_path):
    pool = _pool(tmp_path, 2)
    paths = write_scan_shards([_row(0), _row(1)], pool, tmp_path / "sh")
    t = pq.read_table(paths[0]).to_pylist()
    assert [r["image_sha256"] for r in t] == sorted(r["image_sha256"] for r in t)
    assert t[0]["image"]["bytes"][:4] == b"\x89PNG"


def test_embedding_flag_is_required():
    from marinedata.cli import build_parser

    with pytest.raises(SystemExit):
        build_parser().parse_args(["pool", "assemble", "--pool-dir", "x", "--metadata", "y"])
