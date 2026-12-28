"""Per-direction training targets for local violations.

Each grid cell has a known correspondence, NaN if it has no counterpart.
An optional mask marks cells whose correspondence is unknown.

* The frame's best-fit homography is fitted to the cells that have a counterpart.
* A cell whose counterpart lies at least ``CUT_REFPX`` from the homography's
  prediction is violated; a residual strictly inside (0, ``CUT_REFPX``) carries no
  loss (the matcher's own noise is about 0.2 ref-px median on tripods).
* A cell without a counterpart is violated (added content in B->A, hidden or removed
  content in A->B). If the homography carries the cell outside the other
  frame, the whole-picture move explains the missing match and the cell
  carries no loss. Both targets and readout use
  ``homography.OUT_OF_FRAME_IS_WHOLE_PICTURE`` for this rule.
* Unknown cells carry no loss.
* The optional ``band_preserved`` setting treats residuals in (0, ``CUT_REFPX``)
  as preserved (target 0). On measured camera pairs a residual of exactly
  zero is unlikely, so the default rule can leave the preserved class empty.
  :func:`gconbench.scorer.builder.build_example` applies this option to
  measured truth only, through ``measured_band="preserved"``.

Residuals are compared with a float tolerance of ``FLOAT_TOL_REFPX``: a constructed
residual of exactly 0 (or exactly the cut) must not fall into the band through
round-off of the fit.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from gconbench.scorer.grid import REFPX, cell_centers, in_frame
from gconbench.scorer.homography import (
    OUT_OF_FRAME_IS_WHOLE_PICTURE,
    apply_homography,
    fit_homography,
)

CUT_REFPX = 0.25
FLOAT_TOL_REFPX = 1e-6
IGNORE = 255  # uint8 encoding of a no-loss cell (cache files, trainer)


@dataclass(frozen=True)
class DirectionTarget:
    """Per-cell target of one direction: violated (loss towards 1), ignore (no loss)."""

    violated: np.ndarray  # (G, G) bool
    ignore: np.ndarray  # (G, G) bool, disjoint from violated
    homography: np.ndarray  # the fitted whole-picture homography (identity if none fits)

    def as_uint8(self) -> np.ndarray:
        """0 = preserved, 1 = violated, IGNORE = no loss (the cache encoding)."""
        out = self.violated.astype(np.uint8)
        out[self.ignore] = IGNORE
        return out


def direction_target(
    match: np.ndarray,
    unknown: np.ndarray | None = None,
    cut_refpx: float = CUT_REFPX,
    band_preserved: bool = False,
) -> DirectionTarget:
    """Target of one direction from its known correspondence ``match`` (G, G, 2)."""
    g = match.shape[0]
    grid = cell_centers(g)
    unknown = np.zeros((g, g), dtype=bool) if unknown is None else unknown.astype(bool)
    finite = np.isfinite(match).all(axis=-1)
    has = finite & ~unknown
    h = fit_homography(grid[has], match[has], tau_min_refpx=FLOAT_TOL_REFPX)
    if h is None:
        h = np.eye(3)
    pred = apply_homography(h, grid)
    resid = np.full((g, g), np.nan)
    resid[has] = np.linalg.norm(match[has] - pred[has], axis=-1) * REFPX
    with np.errstate(invalid="ignore"):
        moved = has & (resid >= cut_refpx - FLOAT_TOL_REFPX)
        band = has & (resid > FLOAT_TOL_REFPX) & ~moved
    no_counterpart = ~finite & ~unknown
    leaves = no_counterpart & ~in_frame(pred) & OUT_OF_FRAME_IS_WHOLE_PICTURE
    violated = moved | (no_counterpart & ~leaves)
    ignore = unknown | leaves if band_preserved else unknown | band | leaves
    return DirectionTarget(violated=violated, ignore=ignore, homography=h)
