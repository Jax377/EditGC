"""Unit tests for the MEt3R diagnostic helpers (no backbone / GPU needed).

The full render_diagnostics needs the CUDA MEt3R backbone; here we test the pure
``_features_to_pca_rgb`` projection and that the metric advertises diagnostics.
"""

from __future__ import annotations

import numpy as np

from gconbench.metrics.diagnostics import SupportsDiagnostics
from gconbench.metrics.met3r import MEt3RConsistency, _features_to_pca_rgb


def _feat(c: int, h: int, w: int, seed: int) -> object:
    rng = np.random.default_rng(seed)
    arr = rng.standard_normal((c, h, w)).astype(np.float32)

    class _T:  # minimal tensor-like with detach/cpu/float/numpy
        def __init__(self, a):
            self._a = a

        def detach(self):
            return self

        def cpu(self):
            return self

        def float(self):
            return self

        def numpy(self):
            return self._a

    return _T(arr)


def test_pca_rgb_shape_and_dtype() -> None:
    rgb_in, rgb_out = _features_to_pca_rgb(_feat(16, 8, 8, 1), _feat(16, 8, 8, 2))
    for out in (rgb_in, rgb_out):
        assert out.shape == (8, 8, 3)
        assert out.dtype == np.uint8
        assert out.min() >= 0 and out.max() <= 255


def test_pca_rgb_identical_features_map_to_identical_colours() -> None:
    # Shared PCA basis: equal feature maps must produce pixel-identical RGB
    # (so colour drift in the viewer means real feature drift).
    f = _feat(16, 8, 8, 7)
    rgb_in, rgb_out = _features_to_pca_rgb(f, f)
    assert np.array_equal(rgb_in, rgb_out)


def test_met3r_advertises_diagnostics() -> None:
    inst = MEt3RConsistency(device="cpu")
    assert isinstance(inst, SupportsDiagnostics)
