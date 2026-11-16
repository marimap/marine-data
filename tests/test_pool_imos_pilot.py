"""IMOS pilot pieces (r34): resumable fetch, duplicate check, low-vis rule. Offline."""

from __future__ import annotations

import io
from pathlib import Path

import numpy as np
from PIL import Image

from marinedata.pool_fetch_resize import ResizeSpec
from marinedata.pool_imos_manifest import Frame
from marinedata.pool_imos_pilot import (
    DUP_POOL,
    LOW_VIS,
    apply_low_vis,
    dup_vs_pool,
    fetch_ranked,
    outcome,
)


def _tif(color: int, size: int = 64) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (size * 2, size), (color, 10, 10)).save(buf, format="TIFF")
    return buf.getvalue()


class _Client:
    def __init__(self) -> None:
        self.calls: list[str] = []

    def get(self, path: str) -> bytes:
        self.calls.append(path)
        if "bad" in path:
            return b"not an image"
        return _tif(int(path[-6:-4]))


def _frames() -> list[Frame]:
    mk = lambda n: Frame(f"IMOS/AUV/C/r1/{n}.tif", 1, "C", "r1", None, "gtif", "LC16")  # noqa: E731
    return [mk("a10"), mk("a20"), mk("bad00")]


def test_fetch_ranked_stores_jpeg_only_and_resumes(tmp_path: Path) -> None:
    c = _Client()
    log = tmp_path / "status.jsonl"
    rows = fetch_ranked(c, _frames(), tmp_path, ResizeSpec(32, 90), 0, log, workers=2)
    assert [r["status"] for r in rows] == ["fetched", "fetched", "failed"]
    assert rows[2]["excluded_reason"].startswith("decode_failed")
    assert all(p.suffix == ".jpg" for p in (tmp_path / "images").rglob("*") if p.is_file())
    assert max(rows[0]["width"], rows[0]["height"]) == 32 and rows[0]["wire_bytes"] > 0
    again = fetch_ranked(c, _frames(), tmp_path, ResizeSpec(32, 90), 0, log, workers=2)
    assert len(c.calls) == 3 and again == rows


def _rows(n: int) -> list[dict]:
    return [
        {"status": "fetched", "excluded_reason": None, "image_sha256": f"s{i}"} for i in range(n)
    ]


def test_dup_vs_pool_flags_close_rows_only() -> None:
    emb = np.eye(3, dtype=np.float32)
    ref = np.array([[1, 0, 0], [0, 0.8, 0.6]], dtype=np.float32)
    rows = _rows(3)
    rows[2]["excluded_reason"] = "cascade:blurry"
    out = dup_vs_pool(rows, emb, ref, 0.75)
    assert out[0]["excluded_reason"] == DUP_POOL and out[1]["excluded_reason"] == DUP_POOL
    assert out[2]["excluded_reason"] == "cascade:blurry" and rows[0]["excluded_reason"] is None


def test_low_vis_needs_every_feature_and_keeps_earlier_reasons() -> None:
    rows = _rows(3)
    rows[2]["excluded_reason"] = "dup:x"
    feats = {
        "s0": {"laplacian_var": 50.0, "rms_contrast": 0.05},
        "s1": {"laplacian_var": 50.0, "rms_contrast": 0.01},
        "s2": {"laplacian_var": 1.0, "rms_contrast": 0.0},
    }
    out = apply_low_vis(rows, {"laplacian_var": 38.0, "rms_contrast": 0.02}, feats)
    assert [r["excluded_reason"] for r in out] == [None, LOW_VIS, "dup:x"]
    assert [outcome(r) for r in out] == ["kept", LOW_VIS, "dup"]
