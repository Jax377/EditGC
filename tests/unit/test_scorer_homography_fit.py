"""The best-fit homography under a large displaced region.

The fit must return the homography of the majority when a region of 20 or 25 percent
of the frame moved on its own: a rigid shift (the recipe ``move``), a stretch and a
bend (the fields of builder/recipes/local_field.py), at the centre and at a corner,
on exact maps, for the target floor (1e-6 ref-px) and the readout floor (0.25 ref-px).
The original loop started from all points only and a rigid shift of such a
region pulled it; stretch and bend were not pulled and are pinned here.

Tiny synthetic fields whose answer is known by construction; no data, no model.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from gconbench.scorer import homography
from gconbench.scorer.builder.core import Truth
from gconbench.scorer.builder.displace import cap_field, field_move, move_truth
from gconbench.scorer.builder.recipes.local_field import (
    N_ANCHOR_RING,
    DiscWindow,
    StretchField,
    TpsField,
    _px_per_refpx,
)
from gconbench.scorer.builder.regions import MARGIN_FRAC
from gconbench.scorer.builder.targets import FLOAT_TOL_REFPX, direction_target
from gconbench.scorer.grid import REFPX, cell_centers
from gconbench.scorer.homography import apply_homography, fit_homography
from gconbench.scorer.readout import whole_picture_move

G = 96
W = H = 384  # native px of the synthetic frame the fields live on
SHARES = (0.20, 0.25)
PLACES = ("centre", "corner")
FLOORS = (FLOAT_TOL_REFPX, 0.25)


def _box(share: float, place: str) -> np.ndarray:
    """A square of ``share`` of the frame: centred, or in a corner behind the 5 % margin."""
    side = round(math.sqrt(share) * G)
    lo = (G - side) // 2 if place == "centre" else round(MARGIN_FRAC * G)
    m = np.zeros((G, G), dtype=bool)
    m[lo : lo + side, lo : lo + side] = True
    return m


def _shifted(moved: np.ndarray, shift: float, base: np.ndarray | None = None) -> np.ndarray:
    """``base`` (default: the identity) with ``moved`` shifted ``shift`` ref-px along (4, 3)/5."""
    dst = cell_centers(G).copy() if base is None else base.copy()
    dst[moved, 0] += 0.8 * shift / REFPX
    dst[moved, 1] += 0.6 * shift / REFPX
    return dst


def _residual(h: np.ndarray, dst: np.ndarray) -> np.ndarray:
    return np.linalg.norm(apply_homography(h, cell_centers(G)) - dst, axis=-1) * REFPX


def _fit(dst: np.ndarray, floor: float) -> np.ndarray:
    return fit_homography(cell_centers(G).reshape(-1, 2), dst.reshape(-1, 2), tau_min_refpx=floor)


@pytest.mark.parametrize("floor", FLOORS)
@pytest.mark.parametrize("shift", (2.0, 8.0, 32.0))
@pytest.mark.parametrize("place", PLACES)
@pytest.mark.parametrize("share", SHARES)
def test_fit_leaves_out_a_large_rigidly_shifted_region(share, place, shift, floor):
    moved = _box(share, place)
    dst = _shifted(moved, shift)
    resid = _residual(_fit(dst, floor), dst)
    assert resid[~moved].max() < 1e-6
    assert resid[moved].min() > shift - 1e-6


@pytest.mark.parametrize("place", PLACES)
@pytest.mark.parametrize("share", SHARES)
def test_target_of_a_large_moved_region_is_the_region_only(share, place):
    moved = _box(share, place)
    t = direction_target(_shifted(moved, 8.0))
    assert np.array_equal(t.violated, moved)
    assert not t.ignore.any()
    assert np.abs(t.homography - np.eye(3)).max() < 1e-9


@pytest.mark.parametrize("place", PLACES)
def test_whole_picture_move_plus_a_large_local_move(place):
    """The majority follows one homography (not the identity), a 25 % region moved on
    top of it: the fit is the majority's homography."""
    h0 = np.array([[1.03, 0.01, 0.004], [-0.008, 1.02, -0.003], [0.004, -0.003, 1.0]])
    moved = _box(0.25, place)
    dst = _shifted(moved, 6.0, base=apply_homography(h0, cell_centers(G)))
    resid = _residual(_fit(dst, FLOAT_TOL_REFPX), dst)
    assert resid[~moved].max() < 1e-6
    assert resid[moved].min() > 6.0 - 1e-6


def test_majority_is_the_larger_part():
    """A shifted part of 60 % IS the majority: the fit follows it, not the rest."""
    moved = np.zeros((G, G), dtype=bool)
    moved[:, : round(0.6 * G)] = True
    dst = _shifted(moved, 8.0)
    resid = _residual(_fit(dst, FLOAT_TOL_REFPX), dst)
    assert resid[moved].max() < 1e-6
    assert resid[~moved].min() > 8.0 - 1e-6


def _all_points_fit(dst: np.ndarray, floor: float) -> np.ndarray:
    """The loop started from all points."""
    src = cell_centers(G).reshape(-1, 2)
    return homography._refit(src, dst.reshape(-1, 2), np.ones(len(src), dtype=bool), floor)


def test_all_points_result_is_kept_bit_for_bit_where_it_is_right():
    # a 10 % region: the all-points loop already drops it
    moved = np.zeros((G, G), dtype=bool)
    moved[15:45, 15:45] = True
    dst = _shifted(moved, 20.0)
    assert np.array_equal(_fit(dst, FLOAT_TOL_REFPX), _all_points_fit(dst, FLOAT_TOL_REFPX))
    # matcher-like noise below the readout floor: nothing to search
    rng = np.random.default_rng(0)
    noisy = cell_centers(G) + rng.normal(0.0, 0.1 / REFPX, (G, G, 2))
    assert np.array_equal(_fit(noisy, 0.25), _all_points_fit(noisy, 0.25))


def test_all_points_start_alone_is_pulled_by_a_large_region():
    """Why the start is checked: the documented failure of the all-points loop."""
    moved = _box(0.25, "centre")
    dst = _shifted(moved, 8.0)
    assert _residual(_all_points_fit(dst, FLOAT_TOL_REFPX), dst)[~moved].max() > 1.0


def test_fit_is_deterministic():
    dst = _shifted(_box(0.25, "corner"), 8.0)
    assert np.array_equal(_fit(dst, 0.25), _fit(dst, 0.25))


def test_a_degenerate_tile_is_skipped():
    """One tile's counterparts collapse onto a point (no homography fits them): the
    tile start is left out and the others still find the majority."""
    moved = _box(0.20, "centre")
    dst = _shifted(moved, 8.0)
    dead = np.zeros((G, G), dtype=bool)
    dead[: G // 4, : G // 4] = True  # the first tile of the 4 x 4 tiling
    dst[dead] = 0.9
    resid = _residual(_fit(dst, FLOAT_TOL_REFPX), dst)
    assert resid[~moved & ~dead].max() < 1e-6


def test_non_finite_fit_scores_as_infinite():
    src = cell_centers(G).reshape(-1, 2)
    horizon = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [1.0, 0.0, 0.0]])  # den = x
    src0 = src.copy()
    src0[: len(src0) // 2 + 1, 0] = 0.0  # more than half of the points on the horizon
    assert homography._median_residual(horizon, src0, src0) == float("inf")


def test_readout_move_ignores_a_large_shifted_region():
    moved = _box(0.25, "centre")
    disp = (_shifted(moved, 8.0) - cell_centers(G)).astype(np.float32)
    cert = np.ones((G, G), dtype=np.float32)
    move, _ = whole_picture_move(disp, cert)
    assert move < 1e-3


def _stretch_truth(share: float, place: str) -> Truth:
    a = b = 0.25 * math.sqrt(share * W * H)  # support 4a x 4b = share x W x H, axis along x
    half = 2.0 * a
    c = W / 2.0 if place == "centre" else MARGIN_FRAC * W + half
    k = float(np.clip(16.0 * _px_per_refpx(0.0, W, H) / a, -0.35, 0.5))
    field, _ = cap_field(StretchField(c=(c, c), theta=0.0, a=a, b=b, k=k), W, H)
    return move_truth(Truth.identity(G), field_move(field), W, H)


def _bend_truth(share: float, place: str) -> Truth:
    radius = math.sqrt(share * W * H / math.pi)
    c = W / 2.0 if place == "centre" else MARGIN_FRAC * W + radius
    centre = np.array([c, c])
    push = 16.0 * _px_per_refpx(0.3, W, H) * np.array([math.cos(0.3), math.sin(0.3)])
    ring = np.linspace(0.0, 2.0 * math.pi, N_ANCHOR_RING, endpoint=False)
    anchors = [centre + radius * np.array([math.cos(t), math.sin(t)]) for t in ring]
    pts = np.array([centre, *anchors])
    vals = np.vstack([push, np.zeros((len(anchors), 2))])
    tps = TpsField.fit(pts, vals, origin=(c, c), scale=radius)
    field, _ = cap_field(DiscWindow(tps, c=(c, c), radius=radius), W, H)
    return move_truth(Truth.identity(G), field_move(field), W, H)


@pytest.mark.parametrize("kind", ("stretch", "bend"))
@pytest.mark.parametrize("place", PLACES)
@pytest.mark.parametrize("share", SHARES)
def test_stretch_and_bend_supports_leave_the_frame_fit_at_the_identity(kind, share, place):
    truth = (_stretch_truth if kind == "stretch" else _bend_truth)(share, place)
    grid = cell_centers(G)
    for match in (truth.match_ab, truth.match_ba):
        t = direction_target(match)
        move = np.linalg.norm(apply_homography(t.homography, grid) - grid, axis=-1) * REFPX
        assert move.max() < 1e-6
        still = np.linalg.norm(match - grid, axis=-1) * REFPX < 1e-9
        assert 0.70 < still.mean() < 0.95  # the support really is a large minority
        assert not t.violated[still].any()
        assert not t.ignore[still].any()
        assert t.violated.any()
