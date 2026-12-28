"""gconbench.eval.frame_fit recovers a known zoom and reads identity as identity."""

from __future__ import annotations

import cv2
import numpy as np
import pytest
from PIL import Image

from gconbench.eval.frame_fit import frame_fit


def _texture(w: int = 600, h: int = 400) -> Image.Image:
    rng = np.random.default_rng(0)
    noise = rng.integers(0, 256, size=(h // 8, w // 8, 3), dtype=np.uint8)
    img = cv2.resize(noise, (w, h), interpolation=cv2.INTER_CUBIC)
    return Image.fromarray(img)


def test_identity_reads_as_identity():
    a = _texture()
    f = frame_fit(a, a.copy())
    assert f is not None
    assert f.sx == pytest.approx(1.0, abs=1e-3) and f.sy == pytest.approx(1.0, abs=1e-3)
    assert abs(f.dx) < 0.2 and abs(f.dy) < 0.2


def test_a_cover_crop_reads_as_a_zoom_on_the_cut_axis():
    a = _texture()
    # cut 6 px from each side horizontally, keep the height, return at A's size
    b = a.crop((6, 0, 594, 400)).resize((600, 400), Image.Resampling.LANCZOS)
    f = frame_fit(a, b)
    assert f is not None
    assert f.sx == pytest.approx(600 / 588, abs=2e-3)
    assert f.sy == pytest.approx(1.0, abs=2e-3)
