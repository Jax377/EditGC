"""Added content (ADR 0002): foreign donor content pasted into B.

Truth: the pasted region of B has no origin in A (violated in B->A), and the cells of
A whose counterpart it covers have no counterpart in B (violated in A->B). On a single
frame both are the region itself.

* ``add_rect``      hard paste of a donor crop into a rectangle
* ``add_seamless``  donor crop in an ellipse, blended with cv2.seamlessClone
                    (NORMAL_CLONE) and composited back through the ellipse, so only
                    the ellipse changes (the T3 instrument's paste_ellipse_blend)

Parameters (drawn when left out): ``area`` target fraction of the frame (log-uniform
in regions.AREA_RANGE), ``relit`` paste on top of a relit B (p = 0.5 when the source
can relight), ``relight_seed`` the lighting of that B.
"""

from __future__ import annotations

import math

import cv2
import numpy as np

from gconbench.scorer.builder.core import Base, RecipeResult
from gconbench.scorer.builder.regions import (
    AREA_RANGE,
    ASPECT_RANGE,
    DONOR_SCALE,
    box_mask,
    donor_patch,
    ellipse_mask,
    log_uniform,
    place_box,
)
from gconbench.scorer.builder.registry import register_recipe


def _draw(rng: np.random.Generator, area: float | None) -> tuple[float, float, float, float]:
    a = log_uniform(rng, *AREA_RANGE) if area is None else float(area)
    aspect = log_uniform(rng, *ASPECT_RANGE)
    return a, aspect, float(rng.random()), float(rng.random())


def _donor(base: Base, rng: np.random.Generator, pw: int, ph: int) -> tuple[np.ndarray, dict]:
    if base.donor is None:
        raise ValueError(f"source {base.dataset!r} offers no donor content")
    img, scene, item = base.donor(rng)
    scale = float(rng.uniform(*DONOR_SCALE))
    patch = donor_patch(img, pw, ph, scale, float(rng.random()), float(rng.random()))
    return patch, {"donor_scene": scene, "donor_item": item, "donor_scale": scale}


def _pasted(base: Base, img: np.ndarray, mask: np.ndarray, meta: dict, **shape) -> RecipeResult:
    """B with foreign content in ``mask``: the region has no origin in A (cover_b)."""
    meta.update(shape, area_frac=float(mask.mean()))
    return RecipeResult(
        image_b=img, truth=base.truth.cover_b(mask), meta=meta, arrays={"mask_b": mask}
    )


@register_recipe("add_rect", violation="add")
def add_rect(
    base: Base,
    rng: np.random.Generator,
    area: float | None = None,
    relit: bool | None = None,
    relight_seed: int | None = None,
) -> RecipeResult:
    img, meta = base.start_b(rng, relit, relight_seed)
    h, w = img.shape[:2]
    a, aspect, ux, uy = _draw(rng, area)
    box = place_box(w, h, a, aspect, ux, uy)
    x0, y0, bw, bh = box
    patch, dmeta = _donor(base, rng, bw, bh)
    img[y0 : y0 + bh, x0 : x0 + bw] = patch
    meta.update(dmeta)
    return _pasted(
        base,
        img,
        box_mask(w, h, box),
        meta,
        shape="rect",
        area_target=a,
        aspect=aspect,
        box=list(box),
    )


@register_recipe("add_seamless", violation="add")
def add_seamless(
    base: Base,
    rng: np.random.Generator,
    area: float | None = None,
    relit: bool | None = None,
    relight_seed: int | None = None,
) -> RecipeResult:
    img, meta = base.start_b(rng, relit, relight_seed)
    h, w = img.shape[:2]
    a, aspect, ux, uy = _draw(rng, area)
    box = place_box(w, h, a * 4.0 / math.pi, aspect, ux, uy)  # bounding box of the ellipse
    x0, y0, bw, bh = box
    mask = ellipse_mask(w, h, box)
    patch, dmeta = _donor(base, rng, bw, bh)
    src = img.copy()
    src[y0 : y0 + bh, x0 : x0 + bw] = patch
    m8 = mask.astype(np.uint8) * 255
    rx, ry, rw, rh = cv2.boundingRect(m8)
    clone = cv2.seamlessClone(src, img, m8, (rx + rw // 2, ry + rh // 2), cv2.NORMAL_CLONE)
    img[mask] = clone[mask]  # OpenCV perturbs the box outside the mask; keep only the mask
    meta.update(dmeta)
    return _pasted(
        base, img, mask, meta, shape="ellipse", area_target=a, aspect=aspect, box=list(box)
    )
