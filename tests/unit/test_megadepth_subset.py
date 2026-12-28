"""Convert principal points from integer to half-integer pixel coordinates."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("cv2", reason="cv2 not installed")
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))

import download_megadepth_subset as dm


def test_mirror_intrinsics_to_half_integer_adds_half_a_pixel():
    k = np.array([[1187.88, 0.0, 399.5], [0.0, 1187.88, 299.5], [0.0, 0.0, 1.0]])
    out = dm.mirror_intrinsics_to_half_integer(k)
    assert out[0, 2] == 400.0 and out[1, 2] == 300.0
    assert out[0, 0] == 1187.88 and out[2, 2] == 1.0
    assert k[0, 2] == 399.5  # input not mutated
