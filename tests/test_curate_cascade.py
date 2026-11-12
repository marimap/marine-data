"""curate cascade: each cheap stage on synthetic images; thresholds come from CascadeConfig."""

from __future__ import annotations

import io

import numpy as np
import pytest

from marinedata.curate.cascade import (
    Blur,
    Exposure,
    MinSide,
    ModelStage,
    NearEmpty,
    decode,
    laplacian_variance,
    run_cascade,
)
from marinedata.curate.config import CascadeConfig, load_curation_config

PIL = pytest.importorskip("PIL.Image")
CFG = load_curation_config().cascade


def _png(arr: np.ndarray) -> bytes:
    buf = io.BytesIO()
    PIL.fromarray(arr.astype(np.uint8)).save(buf, format="PNG")
    return buf.getvalue()


def _noise(h=400, w=500, mean=120, sd=40, seed=1) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return np.clip(rng.normal(mean, sd, (h, w)), 1, 254)


def _reason(data: bytes, cfg: CascadeConfig = CFG) -> tuple[str | None, str | None]:
    r = run_cascade([("x", data)], cfg)[0]
    return r["cascade_reason"], r["cascade_stage"]


def test_good_image_passes():
    assert _reason(_png(_noise())) == (None, None)


def test_decode_error_and_missing_are_reasons_not_skips(tmp_path):
    assert _reason(b"not an image")[1] == "decode"
    assert _reason(b"not an image")[0].startswith("decode_error")
    res = run_cascade([("a", tmp_path / "nope.jpg"), ("b", None)], CFG)
    assert [r["cascade_reason"] for r in res] == ["missing", "missing"]


def test_min_side():
    assert _reason(_png(_noise(h=200, w=900))) == ("low_res", "min_side")


def test_exposure_dark_bright_clipped():
    assert _reason(_png(_noise(mean=8, sd=4)))[0] == "dark"
    assert _reason(_png(_noise(mean=250, sd=3)))[0] == "overexposed"
    half = _noise(sd=30)
    half[:, : int(half.shape[1] * 0.4)] = 255  # 40 % clipped, mean in range
    assert _reason(_png(half)) == ("clipped", "exposure")


def test_near_empty_water():
    flat = np.full((400, 500), 90.0) + np.random.default_rng(0).normal(0, 0.5, (400, 500))
    assert _reason(_png(flat)) == ("near_empty", "near_empty")


def test_blur_uses_laplacian_variance_threshold_from_config():
    from PIL import ImageFilter

    sharp = _noise()
    blurred = np.asarray(PIL.fromarray(sharp.astype(np.uint8)).filter(ImageFilter.GaussianBlur(8)))
    assert laplacian_variance(blurred.astype(float)) < laplacian_variance(sharp)
    # smooth gradient with some contrast: only the blur stage fails it
    yy, xx = np.mgrid[0:400, 0:500]
    grad = 60 + 0.2 * xx + 0.1 * yy
    assert _reason(_png(grad))[0] == "blurry"
    lenient = CascadeConfig(blur_laplacian_var_min=0.0)
    assert _reason(_png(grad), lenient) == (None, None)
    assert _reason(_png(sharp)) == (None, None)


def test_stage_order_first_failure_names_the_row():
    tiny_dark = _png(_noise(h=50, w=50, mean=5, sd=2))
    assert _reason(tiny_dark) == ("low_res", "min_side")
    assert [s.name for s in (MinSide(CFG), Exposure(CFG), NearEmpty(CFG), Blur(CFG))] == [
        "min_side",
        "exposure",
        "near_empty",
        "blur",
    ]


def test_analysis_copy_is_downscaled_but_size_is_original():
    f = decode(_png(_noise(h=2000, w=3000)), CFG.analysis_max_side_px)
    assert (f.width, f.height) == (3000, 2000) and max(f.gray.shape) == CFG.analysis_max_side_px


def test_model_stage_is_a_protocol_and_nothing_heavy_is_imported():
    class Fake:
        name, model_id, revision = "s1", "fake/model", "0" * 8

        def score(self, paths):
            return [0.0 for _ in paths]

    stage: ModelStage = Fake()
    assert stage.score([]) == []
    import marinedata.curate.cascade as mod

    assert not hasattr(mod, "torch") and not hasattr(mod, "open_clip")
