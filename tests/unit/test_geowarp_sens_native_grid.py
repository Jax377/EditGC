"""Displacement thresholds and block sizes refer to the same fraction of each image grid."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))

import geowarp_sens_common as common


def _maps(g: int, region_disp: float, frac: float = 0.25):
    """Identity maps on a g grid with the top-left square (frac of the side) displaced in x."""
    m = {
        "disp_ab": np.zeros((g, g, 2), np.float32),
        "cert_ab": np.ones((g, g), np.float32),
        "disp_ba": np.zeros((g, g, 2), np.float32),
        "cert_ba": np.ones((g, g), np.float32),
    }
    s = round(g * frac)
    m["disp_ab"][:s, :s, 0] = region_disp
    return m, (s * s) / (g * g)


# r3 units
@pytest.mark.parametrize("g", [560, 640])
def test_moved_threshold_is_the_same_physical_displacement_on_every_grid(g):
    """3 coarse px means 3 * 2/560 normalized units on any grid (0.010714). A displacement
    of 0.0100 is below it on both grids, although it is 3.2 px of a 640 grid."""
    tau = common.TAU_PX * common.PX
    assert tau == pytest.approx(3 * 2 / 560)
    above, area = _maps(g, 0.0110)
    below, _ = _maps(g, 0.0100)
    assert common.spatial_stats(above)["cc_moved3_ab"] == pytest.approx(area)
    assert common.spatial_stats(below)["cc_moved3_ab"] == 0.0


@pytest.mark.parametrize("g", [560, 640])
def test_blocks_keep_r3_frame_fraction(g):
    """70 x 70 blocks (8 px at 560) on every grid: the same frame fraction per block."""
    m, _ = _maps(g, 0.0)
    assert common.spatial_stats(m)["block_n_ab"] == (560 // common.BLOCK) ** 2


def test_block_statistic_at_560_is_unchanged():
    """The frame-fraction path reproduces the 560 reshape path exactly (r3 records stay)."""
    rng = np.random.default_rng(0)
    mag = rng.random((560, 560)).astype(np.float32)
    conf = rng.random((560, 560)) > 0.2
    fast = common.block_median_q(mag, conf)
    general = common._block_median_q_by_fraction(mag, conf, common.BLOCK)
    assert fast == general


def test_block_statistic_sees_the_same_region_on_both_grids():
    """A displaced quarter of the frame gives the same block q90 on 560 and 640."""
    a, _ = _maps(560, 0.05, frac=0.5)
    b, _ = _maps(640, 0.05, frac=0.5)
    qa = common.spatial_stats(a)["block_q90_ab"]
    qb = common.spatial_stats(b)["block_q90_ab"]
    assert qa == pytest.approx(0.05) and qb == pytest.approx(0.05)


def test_mask_stats_still_refuses_a_grid_mismatch():
    """The fail-fast check stays: a mask of another grid than the maps is an error."""
    m, _ = _maps(640, 0.0)
    with pytest.raises(ValueError):
        common.mask_stats(m, np.zeros((560, 560), bool), None)
