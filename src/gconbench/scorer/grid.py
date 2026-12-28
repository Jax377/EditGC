"""The matcher's coarse grid and its coordinate conventions.

RoMa v1 resamples each image independently to a 560 x 560 square and reports, per
cell of that grid, where the cell's content lies in the other image, in normalized
coordinates: x and y in [-1, 1] across the frame, cell centres at
-1 + (2j + 1) / 560 (romatch's ``torch.linspace(-1 + 1/W, 1 - 1/W, W)``). One
normalized unit is W/2 native px along x and H/2 along y.

ref-px is the thesis unit for displacements: normalized value x 256, i.e. pixels of a
512 x 512 image (scripts/geowarp_sens_common.py, runs/human_study/scores_r3.csv).
"""

from __future__ import annotations

import numpy as np

GRID = 560
REFPX = 256.0  # ref-px per normalized unit


def cell_centers(g: int = GRID) -> np.ndarray:
    """(g, g, 2) float64 normalized (x, y) of every cell centre, row-major (y, x)."""
    c = -1.0 + (2.0 * np.arange(g) + 1.0) / g
    xs, ys = np.meshgrid(c, c)
    return np.stack([xs, ys], axis=-1)


def in_frame(xy: np.ndarray) -> np.ndarray:
    """True where a normalized point lies inside the frame [-1, 1]^2 (NaN is outside)."""
    with np.errstate(invalid="ignore"):
        return (np.abs(xy) <= 1.0).all(axis=-1)


def native_index(coord: np.ndarray, size: int) -> np.ndarray:
    """Native pixel index of a normalized coordinate along an axis of ``size`` pixels.

    Pixel k covers normalized [-1 + 2k/size, -1 + 2(k+1)/size). Out-of-range or NaN
    coordinates give -1.
    """
    with np.errstate(invalid="ignore"):
        idx = np.floor((np.asarray(coord, dtype=np.float64) + 1.0) * 0.5 * size)
        bad = ~np.isfinite(idx) | (idx < 0) | (idx >= size)
    out = np.where(bad, -1, idx).astype(np.int64)
    return out


def sample_mask(mask: np.ndarray, xy: np.ndarray) -> np.ndarray:
    """Nearest sample of a native (H, W) boolean mask at normalized points (..., 2).

    Points outside the frame (or NaN) sample False.
    """
    h, w = mask.shape
    ix = native_index(xy[..., 0], w)
    iy = native_index(xy[..., 1], h)
    ok = (ix >= 0) & (iy >= 0)
    out = np.zeros(xy.shape[:-1], dtype=bool)
    out[ok] = mask[iy[ok], ix[ok]]
    return out


def mask_to_grid(mask: np.ndarray, g: int = GRID) -> np.ndarray:
    """A native (H, W) boolean mask sampled at the cell centres of the g x g grid."""
    return sample_mask(np.asarray(mask, dtype=bool), cell_centers(g))
