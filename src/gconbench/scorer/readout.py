"""Local area, whole-picture move and median displacement on the pooled grid.

* local violated area: percent of the frame whose violation probability is above the
  decision cut, per direction; the arm combines the directions (AB, BA, or the max of
  both for SYM and FUSE). The denominator is the whole frame. Cells with no confident
  counterpart that the direction's own whole-picture homography carries out of the
  other frame are left out of the numerator: the readout twin of the target rule's
  no-loss clause (builder/targets.py), controlled by
  ``homography.OUT_OF_FRAME_IS_WHOLE_PICTURE``. Confident cells
  are never left out, so a poorly constrained fit cannot hide a confident violation.
* whole-picture move: mean |H(x) - x| over the frame, in ref-px, of the best-fit
  homography H of the confident (certainty > 0.5) A->B field; NaN when no homography
  fits (no or too few confident cells) or when the fitted one has its horizon on the
  frame (``regular_on_frame``): such a fit counts as no fit, in both directions, so it
  also explains no cell away.
* median: the shipped GeoWarp/RoMa readout, the median |A->B displacement| over
  confident cells, computed exactly as src/gconbench/metrics/geowarp.py does (torch's
  lower median), with its coverage.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass

import numpy as np

from gconbench.metrics.roma_warp import _CERT_THRESH as CERT_THRESH  # the shipped cut
from gconbench.scorer.grid import REFPX, cell_centers, in_frame
from gconbench.scorer.homography import (
    OUT_OF_FRAME_IS_WHOLE_PICTURE,
    apply_homography,
    fit_homography,
)

# Which directions each arm reads (research note section 3a). FUSE reads both like SYM
# (readout as SYM: the max of the two areas); its streams exchange information inside
# the head (gconbench.scorer.head), which the readout does not see.
ARM_DIRECTIONS = {"AB": ("ab",), "BA": ("ba",), "SYM": ("ab", "ba"), "FUSE": ("ab", "ba")}
ARMS = tuple(ARM_DIRECTIONS)


@dataclass(frozen=True)
class ScorerReadout:
    local_area_pct: float
    local_area_ab_pct: float | None
    local_area_ba_pct: float | None
    whole_picture_move_refpx: float
    median_norm: float  # the shipped value (normalized units), NaN when saturated
    median_refpx: float
    coverage_ab: float
    coverage_ba: float

    def as_dict(self) -> dict:
        return asdict(self)


def median_readout(disp_ab: np.ndarray, cert_ab: np.ndarray) -> tuple[float, float]:
    """(median |disp_ab| over cert_ab > 0.5, coverage), bit-identical to the metric."""
    import torch

    mag = torch.linalg.norm(torch.from_numpy(np.ascontiguousarray(disp_ab)), dim=-1)
    conf = torch.from_numpy(np.ascontiguousarray(cert_ab)) > CERT_THRESH
    coverage = float(conf.float().mean())
    med = float(mag[conf].median()) if bool(conf.any()) else float("nan")
    return med, coverage


def fit_direction(disp: np.ndarray, cert: np.ndarray) -> np.ndarray | None:
    """Best-fit homography of one direction's confident field, on that direction's grid."""
    g = disp.shape[0]
    grid = cell_centers(g)
    conf = cert > CERT_THRESH
    return fit_homography(grid[conf], grid[conf] + disp[conf].astype(np.float64))


_FRAME_CORNERS = np.array([[-1.0, -1.0], [1.0, -1.0], [-1.0, 1.0], [1.0, 1.0]])


def regular_on_frame(h: np.ndarray) -> bool:
    """True when the homography's horizon does not touch the frame.

    The denominator h20 * x + h21 * y + h22 is linear, so it has one sign and no zero on
    the whole frame exactly when it has one sign and no zero at the four corners. The fit
    constrains H only on the confident cells, the readout evaluates it on every cell; with
    few confident cells the horizon can lie inside the frame, and then H(x) is huge or
    undefined there.
    """
    den = h[2, 0] * _FRAME_CORNERS[:, 0] + h[2, 1] * _FRAME_CORNERS[:, 1] + h[2, 2]
    return bool(np.isfinite(den).all() and (den.min() > 0.0 or den.max() < 0.0))


def usable_fit(h: np.ndarray | None) -> np.ndarray | None:
    """The fit, or None when there is none or its horizon touches the frame (no fit)."""
    return h if h is not None and regular_on_frame(h) else None


def whole_picture_move(disp_ab: np.ndarray, cert_ab: np.ndarray) -> tuple[float, np.ndarray | None]:
    """(mean |H(x) - x| in ref-px over the frame, H) of the confident A->B field; (NaN,
    None) when no homography fits or the fitted one is not regular on the frame."""
    h = usable_fit(fit_direction(disp_ab, cert_ab))
    if h is None:
        return float("nan"), None
    grid = cell_centers(disp_ab.shape[0])
    move = np.linalg.norm(apply_homography(h, grid) - grid, axis=-1).mean() * REFPX
    return float(move), h


def explained_by_whole_picture(homography: np.ndarray | None, cert: np.ndarray) -> np.ndarray:
    """Cells with no confident counterpart that ``homography`` carries out of the frame."""
    out = np.zeros(cert.shape, dtype=bool)
    if homography is None or not OUT_OF_FRAME_IS_WHOLE_PICTURE:
        return out
    leaves = ~in_frame(apply_homography(homography, cell_centers(cert.shape[0])))
    return leaves & (cert <= CERT_THRESH)


def local_area(prob: np.ndarray, cut: float = 0.5, explained: np.ndarray | None = None) -> float:
    """Percent of the frame with ``prob`` above ``cut``, cells in ``explained`` left out."""
    hit = prob > cut
    if explained is not None:
        hit &= ~explained
    return float(hit.mean() * 100.0)


def readout(
    maps: dict[str, np.ndarray],
    prob_ab: np.ndarray | None,
    prob_ba: np.ndarray | None,
    arm: str = "SYM",
    cut: float = 0.5,
) -> ScorerReadout:
    """All numbers of one pair from its maps and the head's per-cell probabilities."""
    if arm not in ARMS:
        raise ValueError(f"unknown arm {arm!r}; known: {ARMS}")
    move, h_ab = whole_picture_move(maps["disp_ab"], maps["cert_ab"])
    probs = {"ab": prob_ab, "ba": prob_ba}
    areas: dict[str, float] = {}
    for d in ARM_DIRECTIONS[arm]:
        if probs[d] is None:
            raise ValueError(f"arm {arm} needs the {d} probabilities")
        cert = maps[f"cert_{d}"]
        h = h_ab if d == "ab" else usable_fit(fit_direction(maps["disp_ba"], cert))
        areas[d] = local_area(probs[d], cut, explained_by_whole_picture(h, cert))
    combined = max(areas.values())  # one direction: its area; SYM, FUSE: the max of the two
    med, cov_ab = median_readout(maps["disp_ab"], maps["cert_ab"])
    cov_ba = float((maps["cert_ba"] > CERT_THRESH).mean())
    return ScorerReadout(
        local_area_pct=float(combined),
        local_area_ab_pct=areas.get("ab"),
        local_area_ba_pct=areas.get("ba"),
        whole_picture_move_refpx=move,
        median_norm=med,
        median_refpx=med * REFPX if not math.isnan(med) else float("nan"),
        coverage_ab=cov_ab,
        coverage_ba=cov_ba,
    )
