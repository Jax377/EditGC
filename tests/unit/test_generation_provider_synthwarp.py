"""Synth-warp provider unit tests.

Asserts the provider applies the right warp, records family/severity/polarity in
response metadata for the manifest, returns the input unchanged at severity 0,
and is registered. No backbone, no API.
"""

from __future__ import annotations

import numpy as np
import pytest
from PIL import Image

from gconbench.generation.config import ProviderCfg, RetryCfg
from gconbench.generation.providers import build_provider
from gconbench.generation.providers._base import EditError
from gconbench.generation.providers._synthwarp import SynthWarpProvider


def _img(seed: int = 5, size: int = 32) -> Image.Image:
    rng = np.random.default_rng(seed)
    return Image.fromarray(rng.integers(0, 256, size=(size, size, 3), dtype=np.uint8), "RGB")


def _provider() -> SynthWarpProvider:
    return SynthWarpProvider(cfg=ProviderCfg(id="synthwarp"), retry=RetryCfg())


def test_geometric_warp_changes_pixels_and_labels_negative():
    src = _img()
    res = _provider().edit(
        src, "homography_tilt", {"family": "homography_tilt", "severity": 0.8}, request_id="r1"
    )
    assert not np.array_equal(np.asarray(res.image), np.asarray(src))
    assert res.response_metadata["family"] == "homography_tilt"
    assert res.response_metadata["polarity"] == "negative"
    assert res.response_metadata["severity"] == "0.8000"
    assert res.request_id == "r1"


def test_photometric_warp_labels_positive():
    res = _provider().edit(
        _img(), "brightness", {"family": "brightness", "severity": 0.5}, request_id="r2"
    )
    assert res.response_metadata["polarity"] == "positive"


def test_severity_zero_returns_input_pixels():
    src = _img()
    res = _provider().edit(src, "barrel", {"family": "barrel", "severity": 0.0}, request_id="r3")
    assert np.array_equal(np.asarray(res.image), np.asarray(src.convert("RGB")))


def test_unknown_family_raises_nontransient_editerror():
    with pytest.raises(EditError) as exc:
        _provider().edit(_img(), "bogus", {"family": "bogus", "severity": 0.5}, request_id="r4")
    assert exc.value.transient is False


def test_registered():
    provider = build_provider(ProviderCfg(id="synthwarp"), RetryCfg())
    assert provider.provider_id == "synthwarp"
    assert provider.model_output_license_label == "synthwarp-deterministic"
