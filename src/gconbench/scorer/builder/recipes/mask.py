"""Mask recipes (ADR 0002): removed, duplicated and moved content.

The region is an object of the frame (or an ellipse, see builder/objects.py). Truth,
all on B's canvas:

* ``remove``     the object is erased (Telea over the dilated mask). Its cells have
                 no origin in B->A and the A content that lay there has no counterpart
                 in A->B; the dilation ring is resynthesised background, ambiguous in
                 both directions (no loss). ``Truth.cover_b`` with an ambiguous ring.
* ``duplicate``  the object is copied (hard edge) to a place that does not touch its
                 dilated mask. The copy has no origin (B->A) and hides the A content
                 under it (A->B); the original is preserved. ``Truth.cover_b``.
* ``move``       the object is erased as in ``remove``, then pasted ``distance_refpx``
                 away in a drawn direction. A->B: the object's A cells move by the
                 shift and the A content under its new place is covered; B->A: the
                 moved object's correspondence is its old place and the vacated part
                 of the old place has no origin. Both places are violated in both
                 directions. ``Truth.move_b``.

Parameters (drawn when left out): ``area`` target fraction of the frame (log-uniform
in regions.AREA_RANGE; an object near it is taken), ``relit`` / ``relight_seed`` as
for the add recipes, ``region`` "object" or "ellipse", and for ``move``
``distance_refpx`` (log-uniform in ``MOVE_RANGE_REFPX``).
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from gconbench.scorer.builder.core import Base, RecipeResult, Truth
from gconbench.scorer.builder.objects import (
    MAX_TRIES,
    REFPX_SIDE,
    Place,
    bbox,
    dilate,
    edit_l1,
    fits,
    inpaint,
    paste_shifted,
    pick_region,
    shift_mask,
    shift_refpx,
)
from gconbench.scorer.builder.regions import log_uniform
from gconbench.scorer.builder.registry import register_recipe

MOVE_RANGE_REFPX = (1.0, 64.0)


def _result(
    before: np.ndarray,
    img: np.ndarray,
    truth: Truth,
    meta: dict[str, Any],
    mask: np.ndarray,
    ring: np.ndarray,
    dest: np.ndarray | None = None,
) -> RecipeResult:
    changed = mask | ring if dest is None else mask | ring | dest
    meta.update(area_frac=float(mask.mean()), edit_l1=edit_l1(before, img, changed))
    arrays = {"mask_b": mask, "ring_b": ring}
    if dest is not None:
        arrays["dest_b"] = dest
    return RecipeResult(image_b=img, truth=truth, meta=meta, arrays=arrays)


@register_recipe("remove", violation="remove")
def remove(
    base: Base,
    rng: np.random.Generator,
    area: float | None = None,
    relit: bool | None = None,
    relight_seed: int | None = None,
    region: str | None = None,
) -> RecipeResult:
    img, meta = base.start_b(rng, relit, relight_seed)
    reg = pick_region(base, img.shape[:2], rng, area, lambda m, r: True, region)
    ring = reg.erase & ~reg.mask
    out = inpaint(img, reg.erase)
    truth = base.truth.cover_b(reg.mask, ring if ring.any() else None)
    meta.update(reg.meta)
    return _result(img, out, truth, meta, reg.mask, ring)


def _duplicate_offset(m: np.ndarray, rng: np.random.Generator) -> tuple[int, int] | None:
    """A drawn offset that keeps the copy inside the frame and off the dilated original
    (the T2 battery's duplicate_offset)."""
    h, w = m.shape
    x0, y0, x1, y1 = bbox(m)
    guard = dilate(m)
    ys, xs = np.nonzero(m)
    for _ in range(MAX_TRIES):
        dx = int(rng.integers(0, w - (x1 - x0) + 1)) - x0
        dy = int(rng.integers(0, h - (y1 - y0) + 1)) - y0
        if (dx, dy) != (0, 0) and not guard[ys + dy, xs + dx].any():
            return dx, dy
    return None


@register_recipe("duplicate", violation="duplicate")
def duplicate(
    base: Base,
    rng: np.random.Generator,
    area: float | None = None,
    relit: bool | None = None,
    relight_seed: int | None = None,
    region: str | None = None,
) -> RecipeResult:
    img, meta = base.start_b(rng, relit, relight_seed)
    reg = pick_region(base, img.shape[:2], rng, area, _duplicate_offset, region)
    dx, dy = reg.placement
    dest = shift_mask(reg.mask, dx, dy)
    out = paste_shifted(img, img, reg.mask, dx, dy)
    meta.update(reg.meta, offset_px=[dx, dy])
    ring = np.zeros_like(reg.mask)
    return _result(img, out, base.truth.cover_b(dest), meta, reg.mask, ring, dest)


def _move_offset(distance_refpx: float) -> Place:
    def place(m: np.ndarray, rng: np.random.Generator) -> tuple[int, int] | None:
        h, w = m.shape
        for _ in range(MAX_TRIES):
            theta = float(rng.uniform(0.0, 2.0 * math.pi))
            dx = round(distance_refpx * math.cos(theta) * w / REFPX_SIDE)
            dy = round(distance_refpx * math.sin(theta) * h / REFPX_SIDE)
            if (dx, dy) == (0, 0):
                dx = 1 if math.cos(theta) >= 0 else -1
            if fits(m, dx, dy):
                return dx, dy
        return None

    return place


@register_recipe("move", violation="move")
def move(
    base: Base,
    rng: np.random.Generator,
    area: float | None = None,
    distance_refpx: float | None = None,
    relit: bool | None = None,
    relight_seed: int | None = None,
    region: str | None = None,
) -> RecipeResult:
    img, meta = base.start_b(rng, relit, relight_seed)
    if distance_refpx is None:
        distance_refpx = log_uniform(rng, *MOVE_RANGE_REFPX)
    h, w = img.shape[:2]
    reg = pick_region(base, (h, w), rng, area, _move_offset(float(distance_refpx)), region)
    dx, dy = reg.placement
    dest = shift_mask(reg.mask, dx, dy)
    out = paste_shifted(inpaint(img, reg.erase), img, reg.mask, dx, dy)
    truth = base.truth.move_b(reg.mask, dest, (2.0 * dx / w, 2.0 * dy / h), reg.erase)
    meta.update(
        reg.meta,
        distance_refpx=float(distance_refpx),
        offset_px=[dx, dy],
        shift_refpx=shift_refpx(dx, dy, w, h),
    )
    ring = reg.erase & ~reg.mask
    return _result(img, out, truth, meta, reg.mask, ring, dest)
