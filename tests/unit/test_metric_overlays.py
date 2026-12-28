"""Pure overlay-geometry helpers for diagnostic layers (no model needed).

The up-vector quiver (perspective) and the horizon line (geocalib) are computed
by small pure functions so they can be tested without loading a backbone.
"""

from __future__ import annotations

import numpy as np

from gconbench.metrics.calibration import horizon_overlay
from gconbench.metrics.perspective import up_field_overlay
from gconbench.metrics.vanishing import vp_overlay


def test_up_field_overlay_shape_and_arrows() -> None:
    # A constant "up" field pointing in -y (image up).
    up = np.zeros((2, 40, 60), dtype=np.float32)
    up[1] = -1.0
    ov = up_field_overlay(up, n=10)
    assert ov["width"] == 60 and ov["height"] == 40
    assert len(ov["arrows"]) > 0
    # Each arrow is [x, y, dx, dy]; dx ~ 0, dy < 0 (points up), unit-ish length.
    x, y, dx, dy = ov["arrows"][0]
    assert 0 <= x < 60 and 0 <= y < 40
    assert abs(dx) < 1e-3 and dy < 0


def test_horizon_overlay_level_when_no_roll() -> None:
    ov = horizon_overlay(vfov_deg=50.0, roll_deg=0.0, pitch_deg=0.0, width=200, height=100)
    assert ov["width"] == 200 and ov["height"] == 100
    _x1, y1, _x2, y2 = ov["lines"][0]
    # No roll, no pitch -> horizontal line through the vertical centre.
    assert abs(y1 - y2) < 1e-6
    assert abs(y1 - 50.0) < 1e-6


def test_horizon_overlay_pitch_shifts_line() -> None:
    flat = horizon_overlay(50.0, 0.0, 0.0, 200, 100)["lines"][0]
    pitched = horizon_overlay(50.0, 0.0, 15.0, 200, 100)["lines"][0]
    # Positive pitch moves the horizon down (larger y).
    assert pitched[1] > flat[1]


def test_horizon_overlay_roll_tilts_line() -> None:
    _x1, y1, _x2, y2 = horizon_overlay(50.0, 20.0, 0.0, 200, 100)["lines"][0]
    assert abs(y1 - y2) > 1e-3  # tilted


def test_vp_overlay_finite_vp_converges_at_pixel() -> None:
    # Straight-ahead VP w=(0,0,1) projects to the image centre (256,256 @ 512).
    ov = vp_overlay(np.array([[0.0, 0.0, 1.0]]), focal=1.0, size=512)
    assert ov["width"] == 512 and ov["height"] == 512
    assert len(ov["lines"]) == 8  # one ray per anchor
    for line in ov["lines"]:
        assert abs(line[0] - 256.0) < 1e-6 and abs(line[1] - 256.0) < 1e-6


def test_vp_overlay_shifts_with_direction() -> None:
    # VP to the right: x_px = (1/1)*focal*256 + 256 = 512 for focal=1.
    ov = vp_overlay(np.array([[1.0, 0.0, 1.0]]), focal=1.0, size=512)
    assert abs(ov["lines"][0][0] - 512.0) < 1e-6


def test_vp_overlay_infinite_vp_draws_parallels() -> None:
    # |w2| ~ 0 -> family of parallel lines instead of converging rays.
    ov = vp_overlay(np.array([[1.0, 0.0, 0.0]]), focal=1.0, size=512)
    assert len(ov["lines"]) == 5


def test_up_field_overlay_drops_non_finite_samples() -> None:
    """NaN samples must not reach the overlay JSON (not valid JSON)."""
    up = np.full((2, 40, 60), np.nan, dtype=np.float32)
    ov = up_field_overlay(up, n=10)
    assert ov["arrows"] == []


def test_horizon_overlay_non_finite_calibration_yields_no_lines() -> None:
    ov = horizon_overlay(float("nan"), 0.0, 0.0, 200, 100)
    assert ov["lines"] == []
    assert ov["width"] == 200 and ov["height"] == 100


def test_vp_overlay_drops_non_finite_lines() -> None:
    ov = vp_overlay(np.array([[np.nan, 0.0, 1.0]]), focal=1.0, size=512)
    assert all(all(np.isfinite(c) for c in ln) for ln in ov["lines"])
