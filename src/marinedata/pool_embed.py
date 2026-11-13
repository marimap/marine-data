"""The SSCD embedding stage of ``pool assemble``: pinned weights -> one unit vector per image.

The weights are never downloaded here. A missing file or a sha256 other than
:data:`marinedata.dedup.embed.SSCD_SHA256` raises: a run never claims ``sscd`` on other weights."""

from __future__ import annotations

import hashlib
from collections.abc import Callable, Sequence
from pathlib import Path

import numpy as np

from .dedup.embed import EMBED_DIM, SSCD_SHA256

EmbedFn = Callable[[Sequence[Path]], np.ndarray]


class SSCDWeightsError(RuntimeError):
    """The SSCD weights are missing or are not the pinned file."""


def verify_sscd_weights(path: str | Path) -> Path:
    p = Path(path)
    if not p.is_file():
        raise SSCDWeightsError(f"SSCD weights {p} not found (never downloaded at assemble time)")
    h = hashlib.sha256()
    with p.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    if h.hexdigest() != SSCD_SHA256:
        raise SSCDWeightsError(
            f"SSCD weights {p.name}: sha256 {h.hexdigest()[:12]} != pinned {SSCD_SHA256[:12]}"
        )
    return p


def _load(path: Path) -> np.ndarray:
    from PIL import Image

    from .dedup.embed import prepare

    with Image.open(path) as im:
        return prepare(im)


def sscd_embed_fn(weights: str | Path, *, embedder=None, threads: int = 4) -> EmbedFn:  # type: ignore[no-untyped-def]
    """``paths -> (n, 512)`` float32. ``embedder`` is injectable for tests (real: SSCDEmbedder)."""
    if embedder is None:
        from .dedup.embed import SSCDEmbedder

        embedder = SSCDEmbedder(verify_sscd_weights(weights), device="cpu")

    def embed(paths: Sequence[Path]) -> np.ndarray:
        if not paths:
            return np.zeros((0, EMBED_DIM), np.float32)
        keys = [str(p) for p in paths]
        return embedder.embed_keys(keys, lambda k: _load(Path(k)), threads=threads)

    return embed
