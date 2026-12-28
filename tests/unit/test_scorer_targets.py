"""The per-direction target rule of the learned scorer (spec: Training-example builder, Target).

A cell is violated where its known counterpart lies at least 0.25 ref-px away from
where the frame's best-fit homography puts it, or where it has no counterpart at all;
a residual strictly between 0 and 0.25 ref-px carries no loss. Tiny synthetic truths
whose answer is known by construction; no data, no model.
"""

from __future__ import annotations

import numpy as np

from gconbench.scorer.builder.targets import CUT_REFPX, direction_target
from gconbench.scorer.grid import REFPX, cell_centers
from gconbench.scorer.homography import apply_homography, fit_homography

G = 64  # small grid: the rule is resolution-free


def _identity_match(g: int = G) -> np.ndarray:
    return cell_centers(g).copy()


def test_identity_has_no_violation_and_no_ignore():
    t = direction_target(_identity_match())
    assert not t.violated.any()
    assert not t.ignore.any()


def test_no_counterpart_region_is_violated_exactly():
    m = _identity_match()
    hole = np.zeros((G, G), dtype=bool)
    hole[10:20, 30:45] = True
    m[hole] = np.nan
    t = direction_target(m)
    assert np.array_equal(t.violated, hole)
    assert not t.ignore.any()


def test_whole_picture_shift_is_subtracted():
    m = _identity_match()
    m[..., 0] += 3.0 / REFPX  # every cell 3 ref-px to the right, all still inside
    m[..., 1] -= 1.5 / REFPX
    t = direction_target(m)
    assert not t.violated.any()
    assert not t.ignore.any()


def test_residual_cut_and_no_loss_band_after_homography():
    m = _identity_match()
    m[..., 0] += 2.0 / REFPX  # whole-picture shift, removed by the fit
    above = np.zeros((G, G), dtype=bool)
    above[5:10, 5:10] = True
    at_cut = np.zeros((G, G), dtype=bool)
    at_cut[20:24, 40:44] = True
    band = np.zeros((G, G), dtype=bool)
    band[40:50, 10:20] = True
    m[above, 1] += 4.0 / REFPX
    m[at_cut, 1] += CUT_REFPX / REFPX  # exactly the cut counts as violated
    m[band, 1] += 0.1 / REFPX  # inside (0, 0.25): no loss
    t = direction_target(m)
    assert np.array_equal(t.violated, above | at_cut)
    assert np.array_equal(t.ignore, band)


def test_pure_homography_gives_zero_target():
    h = np.array([[0.97, 0.01, 0.003], [-0.008, 0.96, -0.002], [0.004, -0.003, 1.0]])
    grid = cell_centers(G)
    m = apply_homography(h, grid)
    inside = (np.abs(m) <= 1.0).all(-1)
    assert inside.all(), "fixture homography must keep the frame inside"
    t = direction_target(m)
    assert not t.violated.any()
    assert not t.ignore.any()


def test_out_of_frame_by_whole_picture_move_is_ignored_occlusion_is_violated():
    """A cell whose content leaves the frame because of the whole-picture move gets no
    loss; a cell with no counterpart inside the frame stays violated."""
    m = _identity_match()
    m[..., 0] += 0.25  # shift right by 1/8 of the frame width
    leaves = m[..., 0] > 1.0
    m[leaves] = np.nan  # content leaving B's frame has no counterpart in B
    occluded = np.zeros((G, G), dtype=bool)
    occluded[30:36, 10:16] = True
    m[occluded] = np.nan
    t = direction_target(m)
    assert np.array_equal(t.ignore, leaves)
    assert np.array_equal(t.violated, occluded)


def test_band_preserved_makes_only_the_band_preserved():
    """For truth measured on real photos the band (0, 0.25) ref-px is
    preserved (target 0). Violated cells, unknown cells and cells the whole-picture
    move carries out of the frame keep their class."""
    m = _identity_match()
    m[..., 0] += 0.25
    leaves = m[..., 0] > 1.0
    m[leaves] = np.nan
    above = np.zeros((G, G), dtype=bool)
    above[5:10, 5:10] = True
    band = np.zeros((G, G), dtype=bool)
    band[40:50, 10:20] = True
    unknown = np.zeros((G, G), dtype=bool)
    unknown[20:24, 20:24] = True
    m[above, 1] += 4.0 / REFPX
    m[band, 1] += 0.1 / REFPX
    default = direction_target(m, unknown=unknown)
    t = direction_target(m, unknown=unknown, band_preserved=True)
    assert np.array_equal(default.ignore, band | leaves | unknown)
    assert np.array_equal(t.violated, default.violated)
    assert np.array_equal(t.violated, above)
    assert np.array_equal(t.ignore, leaves | unknown)
    assert (t.as_uint8()[band] == 0).all()
    assert np.array_equal(t.homography, default.homography)


def test_unknown_cells_carry_no_loss():
    m = _identity_match()
    unknown = np.zeros((G, G), dtype=bool)
    unknown[:4] = True
    m[unknown] = np.nan
    t = direction_target(m, unknown=unknown)
    assert np.array_equal(t.ignore, unknown)
    assert not t.violated.any()


def test_nothing_has_a_counterpart_is_all_violated():
    m = np.full((G, G, 2), np.nan)
    t = direction_target(m)
    assert t.violated.all()
    assert not t.ignore.any()


def test_robust_fit_ignores_a_minority_moved_region():
    grid = cell_centers(G)
    dst = grid.copy()
    dst[..., 0] += 1.0 / REFPX
    moved = np.zeros((G, G), dtype=bool)
    moved[10:30, 10:30] = True  # about 10 percent of the frame, moved 20 ref-px
    dst[moved, 0] += 20.0 / REFPX
    h = fit_homography(grid.reshape(-1, 2), dst.reshape(-1, 2))
    pred = apply_homography(h, grid)
    resid = np.linalg.norm(dst - pred, axis=-1) * REFPX
    assert resid[~moved].max() < 1e-6
    assert resid[moved].min() > 19.0
