"""Passthrough provider unit tests.

The passthrough provider underpins the calibration floor: it must return the
input pixels unchanged so that (I_in, I_in) scores exactly 0 on every geometry
metric. These tests assert pixel identity and registry wiring without touching
any metric backbone.
"""

from __future__ import annotations

import numpy as np
from PIL import Image

from gconbench.generation.config import ProviderCfg, RetryCfg
from gconbench.generation.providers import build_provider
from gconbench.generation.providers._passthrough import PassthroughProvider


def _rng_image(seed: int = 7, size: int = 48) -> Image.Image:
    rng = np.random.default_rng(seed)
    arr = rng.integers(0, 256, size=(size, size, 3), dtype=np.uint8)
    return Image.fromarray(arr, mode="RGB")


def test_passthrough_returns_identical_pixels() -> None:
    provider = PassthroughProvider(cfg=ProviderCfg(id="passthrough"), retry=RetryCfg())
    src = _rng_image()
    result = provider.edit(src, "Return the input image unchanged.", {}, request_id="r1")
    assert np.array_equal(np.asarray(result.image), np.asarray(src))
    assert result.request_id == "r1"
    assert result.response_metadata["passthrough"] == "true"


def test_passthrough_output_is_a_copy() -> None:
    # The runner reuses its source image; mutating the result must not bleed back.
    provider = PassthroughProvider(cfg=ProviderCfg(id="passthrough"), retry=RetryCfg())
    src = _rng_image()
    result = provider.edit(src, "noop", {}, request_id="r2")
    result.image.putpixel((0, 0), (1, 2, 3))
    assert tuple(np.asarray(src)[0, 0]) != (1, 2, 3) or tuple(src.getpixel((0, 0))) != (1, 2, 3)


def test_passthrough_registered() -> None:
    provider = build_provider(ProviderCfg(id="passthrough"), RetryCfg())
    assert provider.provider_id == "passthrough"
    assert provider.model_output_license_label == "identity-passthrough"
