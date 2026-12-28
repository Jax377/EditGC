"""The cross-sensor cache builder (scripts/training/scannetpp_crossed_prep.py):
camera parsing and the depth-grid scaling it hands to the renderer. Pure checks
on synthetic inputs; no mesh, no video (audit 2026-10-11)."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("cv2", reason="cv2 not installed")
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts" / "training"))

import scannetpp_crossed_prep as xp

CAMERAS_TXT = (
    "# Camera list with one line of data per camera:\n"
    "#   CAMERA_ID, MODEL, WIDTH, HEIGHT, PARAMS[]\n"
    "# Number of cameras: 1\n"
    "1 OPENCV 1920 1440 1436.36 1438.56 958.34 722.485 "
    "0.064039 -0.0740057 -0.000240686 -0.00010271\n"
)


def test_read_iphone_camera_returns_the_image_size(tmp_path):
    p = tmp_path / "cameras.txt"
    p.write_text(CAMERAS_TXT, encoding="utf-8")
    k, dist, width, height = xp.read_iphone_camera(p)
    assert (width, height) == (1920, 1440)
    assert np.isclose(k[0, 2], 958.34) and np.isclose(k[1, 1], 1438.56)
    assert dist.shape == (4,)


def test_iphone_depth_camera_scales_by_width_not_principal_point():
    """The old rule dscale = 560/(2*cx) put the 560-wide depth grid on a 1916.68-px
    virtual image; the image itself is 1920 px wide."""
    k = np.array([[1436.36, 0.0, 958.34], [0.0, 1438.56, 722.485], [0.0, 0.0, 1.0]])
    ks, w, h = xp.iphone_depth_camera(k, 1920, 1440)
    assert (w, h) == (560, 420)
    assert np.isclose(ks[0, 0], 1436.36 * 560 / 1920)
    assert np.isclose(ks[0, 2], 958.34 * 560 / 1920)
