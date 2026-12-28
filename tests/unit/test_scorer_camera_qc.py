"""The pose-vs-mesh screen of the scorer's ScanNet++ scenes: per-scene flags.

Only pairs with enough usable SIFT inliers count towards the end-point error (fewer on
a wide baseline means a wrong fundamental on repeated structure, not a wrong truth),
a scene needs MIN_PAIRS of them for an error verdict, and a low warp ZNCC flags it
whatever SIFT says.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))

import scorer_camera_qc as qc


def _r(epe: float, used: int, zncc: float = 0.9) -> dict:
    return {"epe_median": epe, "n_used": used, "zncc": zncc, "zncc_unwarped": 0.1}


def test_poorly_matched_pairs_do_not_count() -> None:
    v = qc.scene_verdict([_r(0.8, 60), _r(0.9, 80), _r(1.0, 55), _r(900.0, 12)])
    assert v["well_matched"] == 3 and v["median_epe_px"] == 0.9 and v["flags"] == []


def test_error_flag_needs_enough_well_matched_pairs() -> None:
    assert qc.scene_verdict([_r(4.0, 60), _r(5.0, 60)])["flags"] == []
    assert qc.scene_verdict([_r(4.0, 60), _r(5.0, 60), _r(3.0, 70)])["flags"] == ["epe"]


def test_low_warp_zncc_flags_the_scene() -> None:
    rows = [_r(np.nan, 0, 0.3), _r(np.nan, 0, 0.5), _r(np.nan, 0, 0.9)]
    assert qc.scene_verdict(rows)["flags"] == ["zncc"]


def test_landing_at_reads_the_field_at_opencv_points() -> None:
    g, w, h = 4, 8, 8  # 2 native px per cell
    centers = -1.0 + (2.0 * np.arange(g) + 1.0) / g
    xs, ys = np.meshgrid(centers, centers)
    match = np.stack([xs + 0.25, ys], axis=-1)  # everything moves 0.25 normalized = 1 px
    pts = np.array([[3.0, 3.0], [4.5, 2.0]])  # OpenCV coordinates, interior points
    lab = qc.landing_at(match, pts, w, h)
    px = (lab + 1) / 2 * np.array([w, h]) - 0.5
    assert np.allclose(px, pts + np.array([1.0, 0.0]))
