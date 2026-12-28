"""Tests for the deterministic synthetic-warp renderer.

Locks the three properties the calibration controls depend on: severity 0 is the
identity, the effect grows monotonically with severity (so the monotonicity
report is meaningful), and the warp is deterministic (so a ladder is reproducible
from seed + params).
"""

from __future__ import annotations

import numpy as np
import pytest

from gconbench.data.renderers.synthwarp import (
    FAMILIES,
    FAMILY_POLARITY,
    apply_warp,
    family_polarity,
)


def _img(seed: int = 0, size: int = 32) -> np.ndarray:
    # A structured (non-flat) image so geometric warps actually move content.
    rng = np.random.default_rng(seed)
    base = rng.integers(0, 256, size=(size, size, 3), dtype=np.uint8)
    base[8:24, 8:24] = 255  # a bright square gives geometric warps something to move
    return base


@pytest.mark.parametrize("family", FAMILIES)
def test_severity_zero_is_identity(family):
    img = _img()
    out = apply_warp(img, family, 0.0)
    assert np.array_equal(out, img)


@pytest.mark.parametrize("family", FAMILIES)
def test_deterministic(family):
    img = _img()
    a = apply_warp(img, family, 0.6, seed=3)
    b = apply_warp(img, family, 0.6, seed=3)
    assert np.array_equal(a, b)


@pytest.mark.parametrize("family", FAMILIES)
def test_monotonic_in_severity(family):
    img = _img().astype(np.float64)
    low = apply_warp(img.astype(np.uint8), family, 0.2).astype(np.float64)
    high = apply_warp(img.astype(np.uint8), family, 0.9).astype(np.float64)
    d_low = np.abs(low - img).mean()
    d_high = np.abs(high - img).mean()
    assert d_low > 0  # severity 0.2 changes something
    assert d_high > d_low  # more severity -> more change


def test_polarity_split():
    pols = {family_polarity(f) for f in FAMILIES}
    assert pols == {"negative", "positive"}
    assert FAMILY_POLARITY["homography_tilt"] == "negative"  # geometry broken
    assert FAMILY_POLARITY["brightness"] == "positive"  # geometry preserved
    assert family_polarity("nope") == "unknown"


def test_unknown_family_raises():
    with pytest.raises(KeyError):
        apply_warp(_img(), "does_not_exist", 0.5)
