"""Object regions of the mask recipes (remove, duplicate, move): an instance or an ellipse.

Skip id -1 and the largest instance of the frame (usually a wall or floor). An
object is erased over its mask dilated by ``DILATE_PX`` (an ellipse kernel), so no
anti-aliased halo of it survives, with Telea inpainting (radius ``TELEA_RADIUS``);
copies are hard-edged. A source without instance masks, or a frame where no
candidate can be placed, gets an ellipse of the drawn area instead (no dilation: it
has no anti-aliased boundary).

Candidate choice for a drawn area ``a``: the instances whose area lies within a
factor ``AREA_TOL`` of ``a`` in random order, then the others by distance from ``a``
in log area; the first one the recipe can place is taken. ``area_frac`` in the meta
is the area actually taken.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np

from gconbench.scorer.builder.core import Base
from gconbench.scorer.builder.regions import (
    AREA_RANGE,
    ASPECT_RANGE,
    ellipse_mask,
    log_uniform,
    place_box,
)

DILATE_PX = 2
TELEA_RADIUS = 5
AREA_TOL = 2.0
MAX_TRIES = 64
SHRINK = 0.8  # area step of the ellipse fallback when nothing of the drawn area fits
REFPX_SIDE = 512.0  # ref-px of a native shift: dx * 512 / W, dy * 512 / H (grid.REFPX x 2)

# place(mask, rng) -> the recipe's placement of the region (e.g. an offset), or None
Place = Callable[[np.ndarray, np.random.Generator], Any]


@dataclass(frozen=True)
class Region:
    mask: np.ndarray  # (H, W) bool, on B's canvas
    erase: np.ndarray  # what an eraser inpaints: the dilated object, or the ellipse
    placement: Any
    meta: dict[str, Any]


def dilate(mask: np.ndarray, px: int = DILATE_PX) -> np.ndarray:
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * px + 1, 2 * px + 1))
    return cv2.dilate(mask.astype(np.uint8), k) > 0


def inpaint(img: np.ndarray, region: np.ndarray) -> np.ndarray:
    """``img`` (RGB uint8) with ``region`` filled by Telea inpainting."""
    bgr = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
    out = cv2.inpaint(bgr, region.astype(np.uint8) * 255, TELEA_RADIUS, cv2.INPAINT_TELEA)
    return cv2.cvtColor(out, cv2.COLOR_BGR2RGB)


def bbox(mask: np.ndarray) -> tuple[int, int, int, int]:
    """(x0, y0, x1, y1) of a non-empty mask, exclusive upper bounds."""
    ys, xs = np.nonzero(mask)
    return int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1


def fits(mask: np.ndarray, dx: int, dy: int) -> bool:
    h, w = mask.shape
    x0, y0, x1, y1 = bbox(mask)
    return x0 + dx >= 0 and y0 + dy >= 0 and x1 + dx <= w and y1 + dy <= h


def shift_mask(mask: np.ndarray, dx: int, dy: int) -> np.ndarray:
    """``mask`` moved by (dx, dy) native px; the caller guarantees it fits."""
    out = np.zeros_like(mask)
    ys, xs = np.nonzero(mask)
    out[ys + dy, xs + dx] = True
    return out


def paste_shifted(
    dst: np.ndarray, src: np.ndarray, mask: np.ndarray, dx: int, dy: int
) -> np.ndarray:
    """``dst`` with ``src[mask]`` written at mask + (dx, dy) (hard edge)."""
    out = dst.copy()
    ys, xs = np.nonzero(mask)
    out[ys + dy, xs + dx] = src[ys, xs]
    return out


def shift_refpx(dx: int, dy: int, w: int, h: int) -> float:
    return float(math.hypot(dx * REFPX_SIDE / w, dy * REFPX_SIDE / h))


def _candidates(inst: np.ndarray, area: float, rng: np.random.Generator) -> list[int]:
    ids, counts = np.unique(inst[inst >= 0], return_counts=True)
    if len(ids) == 0:
        return []
    keep = np.ones(len(ids), dtype=bool)
    keep[int(np.argmax(counts))] = False
    frac = counts / inst.size
    keep &= (frac >= AREA_RANGE[0]) & (frac <= AREA_RANGE[1])
    ids, frac = ids[keep], frac[keep]
    dist = np.abs(np.log(frac / area))
    near = np.flatnonzero(dist <= math.log(AREA_TOL))
    near_set = set(near.tolist())
    far = [int(i) for i in np.argsort(dist, kind="stable") if int(i) not in near_set]
    order = [int(i) for i in rng.permutation(near)] + far
    return [int(ids[i]) for i in order]


def pick_region(
    base: Base,
    shape: tuple[int, int],
    rng: np.random.Generator,
    area: float | None,
    place: Place,
    region: str | None = None,
) -> Region:
    """The region a mask recipe edits, with the recipe's placement of it.

    ``region``: "object" or "ellipse"; default "object" when the source offers
    instance masks. An object that cannot be placed is skipped; with no placeable
    object the region is an ellipse.
    """
    h, w = shape
    a = log_uniform(rng, *AREA_RANGE) if area is None else float(area)
    if region not in (None, "object", "ellipse"):
        raise ValueError(f"unknown region kind {region!r}")
    if region != "ellipse" and base.objects is not None:
        inst = np.asarray(base.objects())
        if inst.shape != (h, w):
            raise ValueError(f"instance map {inst.shape} does not match B {(h, w)}")
        for iid in _candidates(inst, a, rng):
            m = inst == iid
            pl = place(m, rng)
            if pl is not None:
                meta = {"region": "object", "instance_id": iid, "area_target": a}
                return Region(m, dilate(m), pl, meta)
    elif region == "object":
        raise ValueError(f"source {base.dataset!r} offers no object masks")
    aspect = log_uniform(rng, *ASPECT_RANGE)
    for _ in range(MAX_TRIES):
        box = place_box(w, h, a * 4.0 / math.pi, aspect, float(rng.random()), float(rng.random()))
        m = ellipse_mask(w, h, box)
        pl = place(m, rng)
        if pl is not None:
            meta = {"region": "ellipse", "instance_id": None, "area_target": a, "aspect": aspect}
            return Region(m, m, pl, meta)
    # Nothing of area ``a`` can be placed (e.g. a duplicate near the top of AREA_RANGE,
    # whose copy must not touch the original). Only then: shrink by SHRINK with a fresh
    # aspect per step until it fits. A draw that placed above consumes the generator
    # exactly as before, so examples built before this fallback existed are unchanged.
    placed = a
    while placed * SHRINK >= AREA_RANGE[0]:
        placed *= SHRINK
        aspect = log_uniform(rng, *ASPECT_RANGE)
        for _ in range(MAX_TRIES):
            box = place_box(
                w, h, placed * 4.0 / math.pi, aspect, float(rng.random()), float(rng.random())
            )
            m = ellipse_mask(w, h, box)
            pl = place(m, rng)
            if pl is not None:
                meta = {
                    "region": "ellipse",
                    "instance_id": None,
                    "area_target": a,
                    "area_placed": placed,
                    "aspect": aspect,
                }
                return Region(m, m, pl, meta)
    raise ValueError(f"no placeable region of area {a:.3f} in a {w}x{h} frame")


def edit_l1(before: np.ndarray, after: np.ndarray, changed: np.ndarray) -> float:
    """Mean absolute RGB change over ``changed``, 0..1 (how visible the edit is)."""
    if not changed.any():
        return 0.0
    d = np.abs(after.astype(np.float32) - before.astype(np.float32))[changed]
    return float(d.mean() / 255.0)
