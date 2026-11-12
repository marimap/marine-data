"""Cheap post-fetch cascade (ROADMAP C.5 S0). Each stage returns a reason or None; the first
failing stage names the row's ``cascade_reason``. A stage that cannot run (unreadable file)
fails the row: nothing is skipped silently. Model stages are a protocol only: no weights are
downloaded or loaded in this module."""

from __future__ import annotations

import io
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

import numpy as np

from .config import CascadeConfig


@dataclass(frozen=True)
class Frame:
    """Decoded analysis copy: width/height of the original, gray (0-255 float) at analysis size."""

    width: int
    height: int
    gray: np.ndarray


class CheapStage(Protocol):
    name: str

    def check(self, frame: Frame) -> str | None: ...


class ModelStage(Protocol):
    """Later CLIP/BioCLIP filter (S1/S2). Implementations record ``model_id`` + ``revision``
    per row; this wave ships none, and none may download weights at import or construction."""

    name: str
    model_id: str
    revision: str

    def score(self, paths: Sequence[Path]) -> Sequence[float]: ...


def decode(data: bytes | Path, max_side: int) -> Frame:
    from PIL import Image

    img = Image.open(io.BytesIO(data) if isinstance(data, bytes) else data)
    img.load()
    w, h = img.size
    img = img.convert("L")
    if max(w, h) > max_side:
        scale = max_side / max(w, h)
        img = img.resize((max(1, round(w * scale)), max(1, round(h * scale))))
    return Frame(w, h, np.asarray(img, dtype=np.float64))


def laplacian_variance(gray: np.ndarray) -> float:
    if min(gray.shape) < 3:
        return 0.0
    lap = gray[:-2, 1:-1] + gray[2:, 1:-1] + gray[1:-1, :-2] + gray[1:-1, 2:] - 4 * gray[1:-1, 1:-1]
    return float(lap.var())


@dataclass(frozen=True)
class MinSide:
    cfg: CascadeConfig
    name: str = "min_side"

    def check(self, f: Frame) -> str | None:
        return "low_res" if min(f.width, f.height) < self.cfg.min_side_px else None


@dataclass(frozen=True)
class Exposure:
    cfg: CascadeConfig
    name: str = "exposure"

    def check(self, f: Frame) -> str | None:
        mean = float(f.gray.mean())
        if mean < self.cfg.brightness_min:
            return "dark"
        if mean > self.cfg.brightness_max:
            return "overexposed"
        clipped = float(((f.gray <= 0) | (f.gray >= 255)).mean())
        return "clipped" if clipped > self.cfg.clip_fraction_max else None


@dataclass(frozen=True)
class NearEmpty:
    cfg: CascadeConfig
    name: str = "near_empty"

    def check(self, f: Frame) -> str | None:
        if float(f.gray.std()) < self.cfg.empty_gray_std_min:
            return "near_empty"
        top = np.bincount(f.gray.astype(np.uint8).ravel(), minlength=256).max() / f.gray.size
        return "near_empty" if top > self.cfg.empty_top_level_share_max else None


@dataclass(frozen=True)
class Blur:
    cfg: CascadeConfig
    name: str = "blur"

    def check(self, f: Frame) -> str | None:
        return "blurry" if laplacian_variance(f.gray) < self.cfg.blur_laplacian_var_min else None


def default_stages(cfg: CascadeConfig) -> tuple[CheapStage, ...]:
    # near_empty before blur: a blank frame also has zero Laplacian variance
    return (MinSide(cfg), Exposure(cfg), NearEmpty(cfg), Blur(cfg))


def run_cascade(
    items: Iterable[tuple[str, bytes | Path | None]],
    cfg: CascadeConfig,
    stages: Sequence[CheapStage] | None = None,
    loader: Callable[[bytes | Path, int], Frame] = decode,
) -> list[dict[str, Any]]:
    """One result per item, input order: ``cascade_reason`` None = passed every stage."""
    stages = default_stages(cfg) if stages is None else stages
    out: list[dict[str, Any]] = []
    for item_id, data in items:
        reason, failed = None, None
        if data is None or (isinstance(data, Path) and not data.is_file()):
            reason, failed = "missing", "decode"
        else:
            try:
                frame = loader(data, cfg.analysis_max_side_px)
            except Exception as exc:
                reason, failed = f"decode_error:{type(exc).__name__}", "decode"
            else:
                for st in stages:
                    reason = st.check(frame)
                    if reason:
                        failed = st.name
                        break
        out.append({"item_id": item_id, "cascade_reason": reason, "cascade_stage": failed})
    return out
