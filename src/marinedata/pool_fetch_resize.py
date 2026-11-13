"""Resize-on-fetch and the free-disk guard for ``pool fetch`` (r13, plan C).

:func:`resize_image` takes the raw bytes of one fetched image (already in memory -- raw bytes
are never written to disk) and returns the bytes of the file that is stored instead:
decode, apply the EXIF orientation, downscale so the long side is at most ``max_side``
(Lanczos, never upscaled), RGB JPEG, all EXIF/ICC stripped. The original's sha256, size and
dimensions are returned so the status row keeps them (``orig_*``); the camera location stays
in the row metadata, generalised as before.

:func:`free_bytes` / :class:`DiskLow` implement the guard: below ``min_free_bytes`` on the
output volume the fetch stops cleanly (rows left get ``disk_low``, which is not a final status,
so a re-run resumes).
"""

from __future__ import annotations

import hashlib
import io
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

DISK_LOW = "disk_low"
DECODE_FAILED = "decode_failed"


class DiskLow(RuntimeError):
    """Free space on the output volume fell below the floor; stop, resumable."""


class DecodeFailed(ValueError):
    """The bytes are not a decodable image."""


@dataclass(frozen=True)
class ResizeSpec:
    max_side: int
    jpeg_quality: int = 90

    def __post_init__(self) -> None:
        if self.max_side < 1:
            raise ValueError(f"max_side must be >= 1, got {self.max_side}")
        if not 1 <= self.jpeg_quality <= 100:
            raise ValueError(f"jpeg_quality must be 1..100, got {self.jpeg_quality}")


def free_bytes(path: Path) -> int:
    st = os.statvfs(path)
    return int(st.f_bavail) * int(st.f_frsize)


def check_free(path: Path, min_free_bytes: int) -> None:
    if min_free_bytes <= 0:
        return
    free = free_bytes(path)
    if free < min_free_bytes:
        raise DiskLow(f"free {free / 1e9:.1f} GB < floor {min_free_bytes / 1e9:.1f} GB on {path}")


def resize_image(data: bytes, spec: ResizeSpec) -> tuple[bytes, dict[str, Any]]:
    """Return (jpeg bytes, meta); meta holds orig_sha256/orig_bytes/orig_width/orig_height and
    width/height of the stored image. Raises :class:`DecodeFailed`."""
    from PIL import Image, ImageOps

    meta: dict[str, Any] = {
        "orig_sha256": hashlib.sha256(data).hexdigest(),
        "orig_bytes": len(data),
    }
    try:
        with Image.open(io.BytesIO(data)) as im:
            meta["orig_width"], meta["orig_height"] = im.size
            im.load()
            img = ImageOps.exif_transpose(im)
            img = img.convert("RGB")
    except Exception as exc:  # PIL raises many types (OSError, SyntaxError, bomb errors, ...)
        raise DecodeFailed(f"{type(exc).__name__}: {str(exc)[:160]}") from exc
    w, h = img.size
    long_side = max(w, h)
    if long_side > spec.max_side:
        scale = spec.max_side / long_side
        img = img.resize(
            (max(1, round(w * scale)), max(1, round(h * scale))), Image.Resampling.LANCZOS
        )
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=spec.jpeg_quality, optimize=True)
    meta["width"], meta["height"] = img.size
    return buf.getvalue(), meta
