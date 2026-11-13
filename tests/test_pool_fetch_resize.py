"""pool fetch resize-on-fetch (r13): orientation, no upscale, EXIF strip, disk guard."""

from __future__ import annotations

import hashlib
import io
import os
import zipfile
from pathlib import Path
from types import SimpleNamespace

import pytest
from PIL import Image
from test_pool_fetch import by_item, make_site, rows_of  # noqa: F401

from marinedata.pool_fetch import FetchRow, fetch_source
from marinedata.pool_fetch_resize import (
    DecodeFailed,
    DiskLow,
    ResizeSpec,
    check_free,
    resize_image,
)


def jpeg(size=(400, 200), exif_orientation: int | None = None, color=(200, 30, 30)) -> bytes:
    im = Image.new("RGB", size, color)
    exif = Image.Exif()
    exif[0x010F] = "TestCam"  # Make
    exif[0x8825] = {1: "S", 2: (10.0, 0.0, 0.0)}  # GPS IFD: location must not survive
    if exif_orientation:
        exif[0x0112] = exif_orientation
    buf = io.BytesIO()
    im.save(buf, format="JPEG", exif=exif)
    return buf.getvalue()


def open_(data: bytes) -> Image.Image:
    return Image.open(io.BytesIO(data))


def test_downscale_keeps_aspect_and_records_original():
    raw = jpeg((400, 200))
    out, meta = resize_image(raw, ResizeSpec(100))
    assert open_(out).size == (100, 50) == (meta["width"], meta["height"])
    assert (meta["orig_width"], meta["orig_height"], meta["orig_bytes"]) == (400, 200, len(raw))
    assert meta["orig_sha256"] == hashlib.sha256(raw).hexdigest()


def test_never_upscales_but_still_reencodes():
    raw = jpeg((80, 40))
    out, meta = resize_image(raw, ResizeSpec(1024))
    assert open_(out).size == (80, 40) and (meta["width"], meta["height"]) == (80, 40)


def test_exif_orientation_applied_and_exif_stripped():
    raw = jpeg((400, 200), exif_orientation=6)  # rotate 90 cw -> portrait
    assert open_(raw).getexif().get(0x8825) is not None  # sanity: the input has GPS
    out, meta = resize_image(raw, ResizeSpec(100))
    im = open_(out)
    assert im.size == (50, 100) and (meta["orig_width"], meta["orig_height"]) == (400, 200)
    assert len(im.getexif()) == 0 and im.info.get("icc_profile") is None
    assert b"TestCam" not in out


def test_non_jpeg_and_alpha_become_rgb_jpeg():
    buf = io.BytesIO()
    Image.new("RGBA", (50, 50), (1, 2, 3, 128)).save(buf, format="PNG")
    out, _ = resize_image(buf.getvalue(), ResizeSpec(1024))
    im = open_(out)
    assert im.format == "JPEG" and im.mode == "RGB"


def test_undecodable_raises():
    with pytest.raises(DecodeFailed):
        resize_image(b"not an image" * 10, ResizeSpec(100))


def test_spec_validation():
    with pytest.raises(ValueError):
        ResizeSpec(0)
    with pytest.raises(ValueError):
        ResizeSpec(100, 101)


def test_fetch_stores_only_resized_jpeg_and_keeps_orig_fields(make_site, tmp_path):  # noqa: F811
    raw = jpeg((400, 200))
    site = make_site({"/a.png": raw, "/bad.jpg": b"junk" * 20})
    s = fetch_source(
        "s1", rows_of(site, ["a.png", "bad.jpg"]), tmp_path, 10_000, resize=ResizeSpec(100)
    )
    st = by_item(tmp_path)
    a = st["a.png"]
    assert a["status"] == "fetched" and a["path"].endswith(".jpg")
    stored = (tmp_path / a["path"]).read_bytes()
    assert a["image_sha256"] == hashlib.sha256(stored).hexdigest() != a["orig_sha256"]
    assert (a["width"], a["height"], a["orig_width"], a["orig_height"]) == (100, 50, 400, 200)
    assert a["orig_bytes"] == len(raw) and a["bytes"] == len(stored) and a["url"].endswith("a.png")
    files = [p for p in (tmp_path / "images").rglob("*") if p.is_file()]
    assert len(files) == 1 and raw not in [p.read_bytes() for p in files]  # raw never on disk
    b = st["bad.jpg"]
    assert b["status"] == "fetch_failed" and b["excluded_reason"].startswith("decode_failed")
    assert (s["fetched"], s["failed"]) == (1, 1)


def test_zip_stream_rows_are_resized_too(make_site, tmp_path):  # noqa: F811
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_STORED) as z:
        z.writestr("dir/x.jpg", jpeg((400, 200)))
    site = make_site({"/all.zip": buf.getvalue()})
    rows = [
        FetchRow("s1", "x.jpg", f"{site.base}/all.zip", "x.jpg", "zip_stream"),
        FetchRow("s1", "y.jpg", f"{site.base}/all.zip", "y.jpg", "zip_stream"),
    ]
    s = fetch_source("s1", rows, tmp_path, 10_000, resize=ResizeSpec(100))
    st = by_item(tmp_path)
    assert st["x.jpg"]["width"] == 100 and st["y.jpg"]["status"] == "not_in_zip"
    assert s["not_in_zip"] == 1


def fake_statvfs(free_gb: float):
    def f(_path):
        return SimpleNamespace(f_bavail=int(free_gb * 1e9) // 4096, f_frsize=4096)

    return f


def test_check_free_raises_below_floor(monkeypatch, tmp_path):
    monkeypatch.setattr(os, "statvfs", fake_statvfs(10))
    check_free(tmp_path, 0)  # disabled
    check_free(tmp_path, int(5e9))
    with pytest.raises(DiskLow):
        check_free(tmp_path, int(30e9))


def test_disk_low_stops_cleanly_and_resumes(make_site, monkeypatch, tmp_path):  # noqa: F811
    site = make_site({f"/f{i}.jpg": jpeg((40, 20), color=(i, i, i)) for i in range(4)})
    rows = rows_of(site, [f"f{i}.jpg" for i in range(4)])
    monkeypatch.setattr(os, "statvfs", fake_statvfs(10))
    s = fetch_source("s1", rows, tmp_path, 10**6, resize=ResizeSpec(100), min_free_bytes=int(30e9))
    assert (s["fetched"], s["disk_low"], s["failed"]) == (0, 4, 0)
    assert site.hits == [] and all(r["status"] == "disk_low" for r in by_item(tmp_path).values())
    monkeypatch.undo()  # space is back: the same call resumes and finishes
    s = fetch_source("s1", rows, tmp_path, 10**6, resize=ResizeSpec(100), min_free_bytes=int(30e9))
    assert (s["fetched"], s["disk_low"]) == (4, 0)


def test_disk_low_mid_run_keeps_what_was_stored(make_site, monkeypatch, tmp_path):  # noqa: F811
    site = make_site({f"/f{i}.jpg": jpeg((40, 20), color=(i, i, i)) for i in range(4)})
    rows = rows_of(site, [f"f{i}.jpg" for i in range(4)])
    calls = {"n": 0}

    def sv(_p):
        calls["n"] += 1  # 2 calls per row (unit + ok): rows 0 and 1 pass, then the volume fills
        return fake_statvfs(100 if calls["n"] <= 4 else 1)(_p)

    monkeypatch.setattr(os, "statvfs", sv)
    s = fetch_source("s1", rows, tmp_path, 10**6, min_free_bytes=int(30e9))
    assert (s["fetched"], s["disk_low"]) == (2, 2) and s["failed"] == 0
    assert Path(tmp_path).exists()
