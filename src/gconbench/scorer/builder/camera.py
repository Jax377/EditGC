"""Known geometry of a real camera pair: depth-tested correspondence on the grid.

Each direction is labelled cell by cell from both frames' depth and the relative pose,
the T4 visibility labeller's projection (scripts/geowarp_sens_visibility.py
``covis_strata``, exact bounds) in numpy:

* the cell centre of the source frame, in the source depth grid's pixels
  (u = w (x + 1) / 2: pixel k covers [k, k + 1), RoMa's convention), takes the depth
  of the pixel it lies in, is lifted with that grid's intrinsics, moved by the pose
  and projected with the target grid's intrinsics;
* it is **out of frame** where the projection leaves the target's image rectangle
  [0, w) x [0, h) or falls behind the camera;
* otherwise the target depth is read at **every pixel around the landing point** (the
  pixels with nonzero bilinear weight: one at a pixel centre, two on a centre line,
  four elsewhere). Against each, the point either agrees with the target's depth within
  ``REL_DEPTH_TOL`` (relative to the target's depth), lies behind it, or lies in front
  of it. The point is **occluded** if it lies behind every one of them, **visible** if
  one agrees and it lies behind none (a point in front of a neighbour is a silhouette,
  seen), and **mixed** otherwise: behind one pixel and in agreement with another
  (whether the edge hides it is decided below the pixel), or in front of every surface
  the target sees there (no occlusion explains it).

Reading all pixels around the landing point rather than the nearest one keeps a
landing point that lies within a pixel of a depth edge from being decided by rounding:
the nearest-pixel rule marks a one-cell sliver along every depth edge as occluded on
any camera move, which a scorer would learn as "depth edges are violations"; calling
such points visible instead would shave the edge cell off every true occlusion. They
are mixed, i.e. no loss. A landing point within ``SNAP_PX`` of
a pixel centre reads that pixel alone, so float noise in an exact projection cannot
pull in a neighbour.

Unknown: a source pixel without usable depth (NaN, <= 0, or ``valid`` False, e.g.
anonymised), or a usable landing point next to a target pixel without one. Unknown
and mixed cells carry no loss; out-of-frame and occluded cells have no counterpart.
The per-direction target then follows the one rule of ``targets.py`` (residual after
the best-fit homography from 0.25 ref-px; no counterpart is violated unless the
whole-picture homography carries the cell out of the frame).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from gconbench.scorer.builder.core import Truth
from gconbench.scorer.grid import GRID

REL_DEPTH_TOL = 0.05  # romatch's and the visibility labeller's relative depth test
SNAP_PX = 1e-6

# strata codes; 0 to 4 as in scripts/geowarp_sens_visibility.py (whose OCCLUDED this
# module splits into OCCLUDED and MIXED). "A" is the source of a direction, "B" its target.
UNKNOWN_A, VISIBLE, OUT_OF_FRAME, OCCLUDED, UNKNOWN_B, MIXED = 0, 1, 2, 3, 4, 5
NO_LOSS_CODES = (UNKNOWN_A, UNKNOWN_B, MIXED)
CODE_NAMES = {
    UNKNOWN_A: "unknown_src",
    VISIBLE: "visible",
    OUT_OF_FRAME: "oof",
    OCCLUDED: "occ",
    UNKNOWN_B: "unknown_dst",
    MIXED: "mixed",
}


@dataclass(frozen=True)
class DepthView:
    """One frame's planar-z depth on some pixel grid, with the intrinsics of that grid.

    ``depth[r, c]`` is the depth of pixel (r, c), which covers [c, c + 1) x [r, r + 1)
    in the coordinates ``k`` maps to; NaN or <= 0 means no geometry. ``valid`` False
    marks pixels that must not be used (anonymised). The grid's size fixes the frame:
    normalized x = 2 u / w - 1, whatever the image's own resolution.
    """

    depth: np.ndarray
    k: np.ndarray
    valid: np.ndarray | None = None

    def usable(self) -> np.ndarray:
        d = np.asarray(self.depth, dtype=np.float64)
        with np.errstate(invalid="ignore"):
            ok = np.isfinite(d) & (d > 0)
        if self.valid is not None:
            ok &= np.asarray(self.valid, dtype=bool)
        return ok


def _centers(gh: int, gw: int) -> tuple[np.ndarray, np.ndarray]:
    xs = -1.0 + (2.0 * np.arange(gw) + 1.0) / gw
    ys = -1.0 + (2.0 * np.arange(gh) + 1.0) / gh
    return np.meshgrid(xs, ys)


def _snap(s: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(floor, fraction) of ``s`` with fractions within SNAP_PX of 0 or 1 snapped to 0."""
    i0 = np.floor(s)
    f = s - i0
    up = f > 1.0 - SNAP_PX
    i0 = np.where(up, i0 + 1.0, i0)
    f = np.where(up | (f < SNAP_PX), 0.0, f)
    return i0, f


def direction_strata(
    src: DepthView,
    dst: DepthView,
    t_src_to_dst: np.ndarray,
    grid: tuple[int, int] = (GRID, GRID),
) -> tuple[np.ndarray, np.ndarray]:
    """Strata (gh, gw) uint8 of one direction and the landing points (gh, gw, 2) in the
    target's normalized coordinates (NaN where the source depth is unusable or the point
    falls behind the target camera). ``t_src_to_dst`` (4, 4) maps source-camera to
    target-camera coordinates (OpenCV axes)."""
    gh, gw = grid
    xs, ys = _centers(gh, gw)
    hs, ws = np.asarray(src.depth).shape
    hd, wd = np.asarray(dst.depth).shape
    src_ok, dst_ok = src.usable(), dst.usable()
    d_src = np.asarray(src.depth, dtype=np.float64)
    d_dst = np.asarray(dst.depth, dtype=np.float64)

    u = ws * (xs + 1.0) / 2.0
    v = hs * (ys + 1.0) / 2.0
    iu = np.clip(np.floor(u).astype(np.int64), 0, ws - 1)
    iv = np.clip(np.floor(v).astype(np.int64), 0, hs - 1)
    z0_ok = src_ok[iv, iu]
    z0 = np.where(z0_ok, d_src[iv, iu], np.nan)

    pix = np.stack([u, v, np.ones_like(u)], axis=-1)
    cam = (pix @ np.linalg.inv(np.asarray(src.k, dtype=np.float64)).T) * z0[..., None]
    t = np.asarray(t_src_to_dst, dtype=np.float64)
    cam2 = cam @ t[:3, :3].T + t[:3, 3]
    z2 = cam2[..., 2]
    proj = cam2 @ np.asarray(dst.k, dtype=np.float64).T
    with np.errstate(invalid="ignore", divide="ignore"):
        front_of_cam = z2 > 0
        ub = np.where(front_of_cam, proj[..., 0] / proj[..., 2], np.nan)
        vb = np.where(front_of_cam, proj[..., 1] / proj[..., 2], np.nan)
        inside = front_of_cam & (ub >= 0) & (ub < wd) & (vb >= 0) & (vb < hd)
    landing = np.stack([2.0 * ub / wd - 1.0, 2.0 * vb / hd - 1.0], axis=-1)

    # the target pixels around each landing point
    i0, fx = _snap(np.where(inside, ub, 0.5) - 0.5)
    j0, fy = _snap(np.where(inside, vb, 0.5) - 0.5)
    any_cons = np.zeros((gh, gw), dtype=bool)
    any_behind = np.zeros((gh, gw), dtype=bool)
    any_bad = np.zeros((gh, gw), dtype=bool)
    all_behind = np.ones((gh, gw), dtype=bool)
    for di, wx in ((0, 1.0 - fx), (1, fx)):
        for dj, wy in ((0, 1.0 - fy), (1, fy)):
            ii = (i0 + di).astype(np.int64)
            jj = (j0 + dj).astype(np.int64)
            sup = inside & (wx * wy > 0) & (ii >= 0) & (ii < wd) & (jj >= 0) & (jj < hd)
            ic, jc = np.clip(ii, 0, wd - 1), np.clip(jj, 0, hd - 1)
            ok = dst_ok[jc, ic]
            d = d_dst[jc, ic]
            with np.errstate(invalid="ignore"):
                cons = ok & (np.abs(d - z2) < REL_DEPTH_TOL * d)
                behind = ok & (z2 - d >= REL_DEPTH_TOL * d)
            any_cons |= sup & cons
            any_behind |= sup & behind
            any_bad |= sup & ~ok
            all_behind &= ~sup | behind

    strata = np.full((gh, gw), MIXED, dtype=np.uint8)
    strata[all_behind] = OCCLUDED
    strata[any_cons & ~any_behind] = VISIBLE
    strata[any_bad] = UNKNOWN_B
    strata[~inside] = OUT_OF_FRAME
    strata[~z0_ok] = UNKNOWN_A
    landing[~z0_ok] = np.nan
    return strata, landing


@dataclass(frozen=True)
class CameraTruth:
    """Both directions of a camera pair: the Truth plus the strata it came from."""

    truth: Truth
    strata_ab: np.ndarray
    strata_ba: np.ndarray
    landing_ab: np.ndarray
    landing_ba: np.ndarray

    def fractions(self) -> dict[str, float]:
        """Share of all grid cells per stratum and direction, e.g. ``occ_ab``."""
        out = {}
        for d, s in (("ab", self.strata_ab), ("ba", self.strata_ba)):
            for code, name in CODE_NAMES.items():
                out[f"{name}_{d}"] = float((s == code).mean())
        return out

    def qc_arrays(self) -> dict[str, np.ndarray]:
        """The strata and landing points of both directions, for a Base's ``arrays``."""
        return {
            "strata_ab": self.strata_ab,
            "strata_ba": self.strata_ba,
            "landing_ab": self.landing_ab.astype(np.float32),
            "landing_ba": self.landing_ba.astype(np.float32),
        }


def _truth_half(strata: np.ndarray, landing: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    match = np.where((strata == VISIBLE)[..., None], landing, np.nan)
    return match, np.isin(strata, NO_LOSS_CODES)


def camera_truth(
    view_a: DepthView,
    view_b: DepthView,
    t_ab: np.ndarray,
    g: int = GRID,
) -> CameraTruth:
    """Depth-tested truth of a camera pair on the g x g grids. ``t_ab`` (4, 4) maps
    A-camera to B-camera coordinates (world-to-camera B @ inverse world-to-camera A)."""
    t_ab = np.asarray(t_ab, dtype=np.float64)
    s_ab, l_ab = direction_strata(view_a, view_b, t_ab, (g, g))
    s_ba, l_ba = direction_strata(view_b, view_a, np.linalg.inv(t_ab), (g, g))
    m_ab, u_ab = _truth_half(s_ab, l_ab)
    m_ba, u_ba = _truth_half(s_ba, l_ba)
    return CameraTruth(
        truth=Truth(match_ab=m_ab, match_ba=m_ba, unknown_ab=u_ab, unknown_ba=u_ba, measured=True),
        strata_ab=s_ab,
        strata_ba=s_ba,
        landing_ab=l_ab,
        landing_ba=l_ba,
    )
