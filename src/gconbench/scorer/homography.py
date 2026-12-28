"""The frame's best-fit homography: the boundary between whole-picture and local.

One function serves both sides of the scorer: the training targets fit it to a known
correspondence field, the readout fits it to the confident A->B field of the matcher.

The fit is a Hartley-normalised DLT, refitted on its inliers until the inlier set is
stable (``_refit``). The inlier threshold of a round is max(``tau_min_refpx``, 3 x the
robust sigma of the current inliers' residuals), so on a noisy matcher field it adapts
to the noise instead of chasing it.

The first fit uses all points. That start alone is
not robust: a large region that moved rigidly pulls the first fit so far that no
residual exceeds the threshold, nothing is dropped and the loop stops in round 1 with
the pulled fit (from a region of about 12.5 % of the points, as a rule above 17.5 %).
So the all-points result is checked: if more than half of the points lie further than
``tau_min_refpx`` from it (its median residual is above the floor), the loop is also
started from the points of each tile of a ``TILES`` x ``TILES`` tiling of the points'
bounding box, on a stride subsample. The tile start with the least median residual is
refitted on all points, and it replaces the all-points result if its median residual
is lower and the two homographies differ by at least the floor on average over the
points. Otherwise the all-points result stands, bit for bit as in version 1: on
exact data whose majority follows one homography its median residual is at round-off
level, so nothing is searched.

Limit: see ``fit_homography``.
"""

from __future__ import annotations

import numpy as np

from gconbench.scorer.grid import REFPX

# A cell with no counterpart that the whole-picture homography carries out of the other
# frame is explained by the whole-picture move, not a local violation. One switch for both
# sides: the training target gives such cells no loss (builder/targets.py) and the
# readout leaves them out of the local area (readout.py).
OUT_OF_FRAME_IS_WHOLE_PICTURE = True

# Version of the fitting procedure. Targets are frozen into the scorer caches when they
# are built, so a cache records the version it was built with and is never resumed
# under another (scripts/scorer_build_cache.py). 1: the loop started from all points
# only. 2: the checked start described above.
FIT_VERSION = 2

MIN_POINTS = 16
MAX_FIT_POINTS = 40_000  # deterministic stride subsample for the DLT; residuals use all points
SEARCH_POINTS = 5_000  # stride subsample the tile starts run on
TILES = 4
_MAX_ITER = 20


def apply_homography(h: np.ndarray, pts: np.ndarray) -> np.ndarray:
    """Map normalized points (..., 2) through the 3x3 homography ``h``."""
    p = np.asarray(pts, dtype=np.float64)
    x, y = p[..., 0], p[..., 1]
    den = h[2, 0] * x + h[2, 1] * y + h[2, 2]
    u = (h[0, 0] * x + h[0, 1] * y + h[0, 2]) / den
    v = (h[1, 0] * x + h[1, 1] * y + h[1, 2]) / den
    return np.stack([u, v], axis=-1)


def _conditioner(p: np.ndarray) -> np.ndarray:
    c = p.mean(axis=0)
    d = np.sqrt(((p - c) ** 2).sum(axis=1)).mean()
    s = np.sqrt(2.0) / d if d > 0 else 1.0
    return np.array([[s, 0.0, -s * c[0]], [0.0, s, -s * c[1]], [0.0, 0.0, 1.0]])


def _dlt(src: np.ndarray, dst: np.ndarray) -> np.ndarray | None:
    if len(src) > MAX_FIT_POINTS:
        step = int(np.ceil(len(src) / MAX_FIT_POINTS))
        src, dst = src[::step], dst[::step]
    ts, td = _conditioner(src), _conditioner(dst)
    s = apply_homography(ts, src)
    d = apply_homography(td, dst)
    n = len(s)
    a = np.zeros((2 * n, 9))
    x, y, u, v = s[:, 0], s[:, 1], d[:, 0], d[:, 1]
    a[0::2, 0], a[0::2, 1], a[0::2, 2] = x, y, 1.0
    a[0::2, 6], a[0::2, 7], a[0::2, 8] = -u * x, -u * y, -u
    a[1::2, 3], a[1::2, 4], a[1::2, 5] = x, y, 1.0
    a[1::2, 6], a[1::2, 7], a[1::2, 8] = -v * x, -v * y, -v
    _, sv, vt = np.linalg.svd(a, full_matrices=False)
    if sv[-2] <= 1e-12 * sv[0]:  # rank-deficient: collinear or repeated points
        return None
    hn = vt[-1].reshape(3, 3)
    h = np.linalg.inv(td) @ hn @ ts
    if abs(h[2, 2]) < 1e-12:
        return None
    return h / h[2, 2]


def _residual(h: np.ndarray, src: np.ndarray, dst: np.ndarray) -> np.ndarray:
    return np.linalg.norm(apply_homography(h, src) - dst, axis=1) * REFPX


def _median_residual(h: np.ndarray, src: np.ndarray, dst: np.ndarray) -> float:
    """Median residual in ref-px; inf if the homography is not finite on the points
    (a badly conditioned tile fit can put its horizon inside the frame)."""
    with np.errstate(invalid="ignore", divide="ignore", over="ignore"):
        m = float(np.median(_residual(h, src, dst)))
    return m if np.isfinite(m) else float("inf")


def _refit(
    src: np.ndarray, dst: np.ndarray, inl: np.ndarray, tau_min_refpx: float
) -> np.ndarray | None:
    """The refit loop from the start set ``inl`` (boolean, over the points)."""
    h = None
    for _ in range(_MAX_ITER):
        h_new = _dlt(src[inl], dst[inl])
        if h_new is None:
            return h
        h = h_new
        r = _residual(h, src, dst)
        sigma = 1.4826 * float(np.median(r[inl]))
        tau = max(tau_min_refpx, 3.0 * sigma)
        new = r < tau
        if new.sum() < MIN_POINTS or np.array_equal(new, inl):
            break
        inl = new
    return h


def _tile_starts(src: np.ndarray) -> list[np.ndarray]:
    """One start set per tile of the TILES x TILES tiling of the points' bounding box,
    row by row; tiles with fewer than MIN_POINTS points are left out."""
    lo, hi = src.min(axis=0), src.max(axis=0)
    span = np.where(hi > lo, hi - lo, 1.0)
    ij = np.minimum((TILES * (src - lo) / span).astype(np.int64), TILES - 1)
    tile = ij[:, 1] * TILES + ij[:, 0]
    starts = [tile == k for k in range(TILES * TILES)]
    return [s for s in starts if s.sum() >= MIN_POINTS]


def _mean_difference(h1: np.ndarray, h2: np.ndarray, pts: np.ndarray) -> float:
    """Mean distance between the two homographies' images of ``pts``, in ref-px."""
    with np.errstate(invalid="ignore", divide="ignore", over="ignore"):
        d = np.linalg.norm(apply_homography(h1, pts) - apply_homography(h2, pts), axis=1)
        m = float(d.mean() * REFPX)
    return m if np.isfinite(m) else float("nan")


def _better_start(
    src: np.ndarray, dst: np.ndarray, h_all: np.ndarray, med_all: float, tau_min_refpx: float
) -> np.ndarray | None:
    """The refit from the best tile start, if it beats the all-points fit; else None."""
    step = max(1, int(np.ceil(len(src) / SEARCH_POINTS)))
    s, d = src[::step], dst[::step]
    best, best_med = None, _median_residual(h_all, s, d)
    for start in _tile_starts(s):
        h = _refit(s, d, start, tau_min_refpx)
        if h is None:
            continue
        med = _median_residual(h, s, d)
        if med < best_med:  # strict: ties stay with the earlier start
            best, best_med = h, med
    if best is None or not _mean_difference(best, h_all, s) >= tau_min_refpx:
        return None
    r = _residual(best, src, dst)
    if not np.isfinite(r).all():
        return None
    start = r < max(tau_min_refpx, 3.0 * 1.4826 * float(np.median(r)))
    if start.sum() < MIN_POINTS:
        return None
    h = _refit(src, dst, start, tau_min_refpx)
    if h is None or not _median_residual(h, src, dst) < med_all:
        return None
    if not _mean_difference(h, h_all, src) >= tau_min_refpx:
        return None
    return h


def fit_homography(
    src: np.ndarray, dst: np.ndarray, tau_min_refpx: float = 0.25
) -> np.ndarray | None:
    """Robust best-fit homography mapping normalized ``src`` (N, 2) onto ``dst`` (N, 2).

    Returns None when fewer than ``MIN_POINTS`` finite correspondences exist or the
    points are degenerate.

    Limit, measured (2026-11-16; "share" is the share of the
    fitted points that moved together, away from the rest):

    * Exact maps, target floor (1e-6 ref-px), one rigidly shifted region (square,
      ellipse, band across the frame; at the centre, a corner, an edge; shifted 1,
      8 and 64 ref-px): the homography of the majority is returned in every case up
      to a share of 35 %. A centred square of 40 and 45 % is not left out at 1 and
      8 ref-px, one of 49 % at none of the three shifts (the all-points result is
      returned): every tile then holds too large a part of the region for its
      start to shed it. Ellipses and bands are left out up to 49 %. A share above
      50 % is the majority, and the fit follows it.
    * The smooth fields of the recipes stretch and bend (zero on the support
      boundary) never pulled the all-points loop, on the built caches at supports
      up to 25 % and on synthetic bases up to 45 %, so their targets are the same
      as before.
    * Readout floor (0.25 ref-px), exact maps: a small pull stays. Either the
      median residual of the all-points result is at or below the floor and
      nothing is searched, or it is just above, the tile starts find the majority,
      and the two homographies differ by less than the floor on average. Measured
      for a region of 15 to 25 % moved by 0.5 to 2 ref-px: the whole-picture move
      reads 0.08 to 0.39 ref-px where 0 is true, and at most 5 of 313,600 cells
      are carried out of the frame, so the local area is not touched. From 3
      ref-px every such case is corrected.
    * Matcher maps (DEV held-out pairs, untrained RoMa v2, a moved object of
      17.5 % of the frame or more): the whole-picture move still reads 0.25 ref-px
      or more in 7 % of the Multi-Illumination pairs (their twins: 2 %) and
      0.5 ref-px or more in 3 % (Hypersim: 2 %); in version 1 it read 0.5
      ref-px or more in 43 % and 65 %. In most of the remaining pairs no tile
      start had a smaller median residual, and finer or shifted tiles repair
      none of them.
    * If several regions move differently and no group holds more than half of
      the points, the least median residual need not pick the largest group (not
      measured; no recipe has more than one region).
    """
    src = np.asarray(src, dtype=np.float64).reshape(-1, 2)
    dst = np.asarray(dst, dtype=np.float64).reshape(-1, 2)
    ok = np.isfinite(src).all(axis=1) & np.isfinite(dst).all(axis=1)
    src, dst = src[ok], dst[ok]
    if len(src) < MIN_POINTS:
        return None
    h_all = _refit(src, dst, np.ones(len(src), dtype=bool), tau_min_refpx)
    if h_all is None:
        return None
    med_all = _median_residual(h_all, src, dst)
    if med_all <= tau_min_refpx:
        return h_all  # at least half of the points lie within the floor
    h = _better_start(src, dst, h_all, med_all, tau_min_refpx)
    return h_all if h is None else h
