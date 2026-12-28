"""Composed recipes: a local violation, then a whole-picture move.

Without them no training pair composes the two: the wp_* recipes always carry an empty
local target, so a head learns that a moved frame is clean and reads nothing local in a
pair that also moved as a whole (measured on DEV above about 3 ref-px). A composed recipe
``"<local>+<kind>"`` (7 local recipes x 4 kinds, 28 names) builds B from one generator:

1. The homography, drawn first, from the frame size of the base's B. Its size is "own" or
   "large" (p = 0.5 unless ``wp_size`` pins it): "own" repeats the draws of the recipe
   ``wp_<kind>`` exactly (builder/recipes/whole_picture.py), "large" draws a mean move
   log-uniform in ``LARGE_MOVE_REFPX`` (``wp_move`` pins it) and finds the kind's
   magnitude that makes it (``displace.mean_move_refpx``, the readout's definition) by a
   bracketed root search. ``wp_params`` pins the kind's own parameters by the names the
   wp recipe takes (shift, direction_deg; scale; angle_deg; angle_deg, axis_deg, focal);
   under "large" the magnitude is the search's, so it cannot be pinned.
2. The region's area, unless ``area`` pins it: drawn as the local recipes draw it
   (regions.AREA_RANGE, log-uniform) and capped at min(``AREA_CAP_FRAME``,
   ``AREA_CAP_KEPT`` x kept), kept = the smaller in-frame share of the cell centres under
   H and under H^-1. The robust fit recovers the homography of the majority only up to a
   moved region of about 35 % of the fitted cells (fit version 2), and the
   move carries part of the frame out of the fit. A mask recipe's object above the cap
   gives way to an ellipse of the capped area (``CAP_SLACK``).
3. The local recipe, on the same generator: relit, relight_seed, peak, distance_refpx and
   region pass through and behave as in the plain recipe.
4. The homography applied to its result: the image rendered with a black pad, as the wp
   recipes pad, and the truth composed with ``displace.move_truth``. So A->B is H after
   the local move, B->A the local move's inverse after H^-1, and the target rule
   (targets.py) finds H as the best fit and the local violation, carried by H, as the
   residual.

Meta: the local recipe's meta as it is, plus ``wp_kind``, ``wp_size``, ``wp_params``
(the kind's parameters, pinned or drawn), ``wp_homography_norm`` (row-major),
``wp_move_refpx``, ``wp_move_target`` (under "large"), ``twin``, and with a drawn area
``area_drawn``, ``area_cap`` and ``wp_kept``. Never ``whole_picture``: the readers
(scripts/scorer_eval_tracer.py, scorer/ablation.py) take such a pair as a move with an
empty target. The local recipe's native masks are kept as ``pre_wp_<name>``, on the
canvas before the move.

Twin (``twin=True``): the same draws for the homography and the area, then B as the local
recipe would start from it (``Base.start_b``) moved by the same homography, without the
violation: a wp-only pair with an empty local target. From an identically seeded
generator, or with the same ``wp_seed``, ``relit`` and ``relight_seed``, it is the composed
pair's frame and move without the violation (a DEV twin, plans.dev_composed_plan).

``wp_seed``: the homography is drawn from ``np.random.default_rng(wp_seed)`` instead of the
recipe's generator, so a plan can give a pair and its twin one move although their
generators differ (they are seeded by the parameters, builder/build.py).
"""

from __future__ import annotations

import math
from collections.abc import Callable
from functools import lru_cache
from typing import Any

import cv2
import numpy as np
from scipy.optimize import brentq

from gconbench.scorer.builder.core import Base, RecipeResult
from gconbench.scorer.builder.displace import (
    homography_move,
    mean_move_refpx,
    move_truth,
    normalized_homography,
    render,
)
from gconbench.scorer.builder.recipes.add import add_rect, add_seamless
from gconbench.scorer.builder.recipes.local_field import bend, stretch
from gconbench.scorer.builder.recipes.mask import duplicate, move, remove
from gconbench.scorer.builder.recipes.whole_picture import (
    FOCAL_RANGE,
    ROTATE_DEG_RANGE,
    SHIFT_RANGE,
    TILT_DEG_RANGE,
    ZOOM_RANGE,
    _about_centre,
    _signed,
    tilt_homography,
)
from gconbench.scorer.builder.regions import AREA_RANGE, log_uniform
from gconbench.scorer.builder.registry import register_recipe
from gconbench.scorer.grid import GRID, REFPX, cell_centers, in_frame
from gconbench.scorer.homography import apply_homography

# name -> (function, ADR 0002 violation type). A table, not get_recipe: this module is
# imported by the registry's discovery, which a lookup would enter again. A unit test
# checks it against the registry.
LOCAL_RECIPES: dict[str, tuple[Callable[..., RecipeResult], str]] = {
    "add_rect": (add_rect, "add"),
    "add_seamless": (add_seamless, "add"),
    "bend": (bend, "bend"),
    "duplicate": (duplicate, "duplicate"),
    "move": (move, "move"),
    "remove": (remove, "remove"),
    "stretch": (stretch, "stretch"),
}
WP_KINDS = ("shift", "zoom", "rotate", "tilt")
SIZES = ("own", "large")
LARGE_MOVE_REFPX = (3.0, 40.0)  # mean move of a "large" draw, log-uniform
AREA_CAP_FRAME = 0.20  # of the frame
AREA_CAP_KEPT = 0.30  # of the in-frame share kept under H and H^-1
# The mask recipes take an object near the drawn area, up to a factor objects.AREA_TOL
# from it, so the cap alone does not bound their region: with a drawn area, an object
# above CAP_SLACK x the cap is replaced by an ellipse of the capped area, drawn from the
# same generator state (meta region_fallback). Found while writing this module: a centred
# 25 % square moved 1 or 8 ref-px under a zoom of 1.2 pulled the fit off H.
MASK_LOCALS = ("remove", "duplicate", "move")
CAP_SLACK = 1.05

# the kind's magnitude (the parameter a "large" draw solves for) and the upper end of its
# search bracket, far above a 40 ref-px mean move on any frame aspect
_MAGNITUDE = {"shift": "shift", "zoom": "scale", "rotate": "angle_deg", "tilt": "angle_deg"}
_BRACKET = {"shift": 512.0, "zoom": 0.9, "rotate": 90.0, "tilt": 30.0}
_PARAMS = {
    "shift": ("shift", "direction_deg"),
    "zoom": ("scale",),
    "rotate": ("angle_deg",),
    "tilt": ("angle_deg", "axis_deg", "focal"),
}


def recipe_name(local: str, kind: str) -> str:
    return f"{local}+{kind}"


@lru_cache(maxsize=1)
def _centres() -> np.ndarray:
    c = cell_centers(GRID)
    c.setflags(write=False)
    return c


def kept_share(hn: np.ndarray) -> float:
    """The smaller in-frame share of the cell centres under the normalized homography
    ``hn`` and under its inverse: the part of each frame the move keeps."""
    c = _centres()
    inv = np.linalg.inv(hn)
    with np.errstate(invalid="ignore", divide="ignore", over="ignore"):
        fwd = float(in_frame(apply_homography(hn, c)).mean())
        bwd = float(in_frame(apply_homography(inv / inv[2, 2], c)).mean())
    return min(fwd, bwd)


def area_cap(kept: float) -> float:
    return min(AREA_CAP_FRAME, AREA_CAP_KEPT * kept)


def _homography(kind: str, p: dict[str, float], w: int, h: int) -> np.ndarray:
    """The px homography of the kind's parameters, built as the wp recipe builds it."""
    if kind == "shift":
        t = math.radians(p["direction_deg"])
        m = p["shift"]
        dx, dy = m / REFPX * math.cos(t) * w / 2.0, m / REFPX * math.sin(t) * h / 2.0
        return np.array([[1.0, 0.0, dx], [0.0, 1.0, dy], [0.0, 0.0, 1.0]])
    if kind == "zoom":
        s = p["scale"]
        return _about_centre(np.diag([s, s, 1.0]), w, h)
    if kind == "rotate":
        co, si = math.cos(math.radians(p["angle_deg"])), math.sin(math.radians(p["angle_deg"]))
        return _about_centre(np.array([[co, -si, 0.0], [si, co, 0.0], [0.0, 0.0, 1.0]]), w, h)
    return tilt_homography(w, h, p["angle_deg"], p["axis_deg"], p["focal"])


def _own(rng: np.random.Generator, kind: str, pins: dict[str, Any]) -> dict[str, float]:
    """The draws of wp_<kind>, in its order, a pinned parameter skipping its draw."""

    def get(name, draw):
        return float(pins[name]) if pins.get(name) is not None else float(draw())

    if kind == "shift":
        m = get("shift", lambda: log_uniform(rng, *SHIFT_RANGE))
        return {"shift": m, "direction_deg": get("direction_deg", lambda: rng.uniform(0.0, 360.0))}
    if kind == "zoom":
        return {"scale": get("scale", lambda: 1.0 + _signed(rng, *ZOOM_RANGE))}
    if kind == "rotate":
        return {"angle_deg": get("angle_deg", lambda: _signed(rng, *ROTATE_DEG_RANGE))}
    a = get("angle_deg", lambda: _signed(rng, *TILT_DEG_RANGE))
    ax = get("axis_deg", lambda: rng.uniform(0.0, 180.0))
    return {
        "angle_deg": a,
        "axis_deg": ax,
        "focal": get("focal", lambda: rng.uniform(*FOCAL_RANGE)),
    }


def _large(
    rng: np.random.Generator, kind: str, pins: dict[str, Any], move: float | None, w: int, h: int
) -> tuple[dict[str, float], float]:
    """A mean move drawn log-uniform in LARGE_MOVE_REFPX (or pinned), the kind's other
    parameters drawn as wp_<kind> draws them, and its magnitude solved for that move."""
    mag = _MAGNITUDE[kind]
    if pins.get(mag) is not None:
        raise ValueError(f"a large {kind} solves its {mag}; it cannot be pinned")
    target = log_uniform(rng, *LARGE_MOVE_REFPX) if move is None else float(move)
    p: dict[str, float] = {}
    sign = 1.0
    if kind == "shift":  # a direction instead of a sign
        dd = pins.get("direction_deg")
        p["direction_deg"] = float(dd) if dd is not None else float(rng.uniform(0.0, 360.0))
    else:  # _signed's order: the size, then the sign
        sign = 1.0 if rng.random() < 0.5 else -1.0
    if kind == "tilt":
        ax, f = pins.get("axis_deg"), pins.get("focal")
        p["axis_deg"] = float(ax) if ax is not None else float(rng.uniform(0.0, 180.0))
        p["focal"] = float(f) if f is not None else float(rng.uniform(*FOCAL_RANGE))

    def params_of(m: float) -> dict[str, float]:
        v = 1.0 + sign * m if kind == "zoom" else sign * m
        return {**p, mag: v}

    def excess(m: float) -> float:
        return (
            mean_move_refpx(normalized_homography(_homography(kind, params_of(m), w, h), w, h))
            - target
        )

    hi = _BRACKET[kind]
    if not excess(hi) > 0.0:
        raise ValueError(f"no {kind} up to {hi} moves the frame by {target} ref-px")
    m = brentq(excess, 0.0, hi, xtol=1e-13, rtol=4 * np.finfo(float).eps, maxiter=200)
    return params_of(float(m)), target


def draw_homography(
    rng: np.random.Generator,
    kind: str,
    w: int,
    h: int,
    size: str | None = None,
    params: dict[str, Any] | None = None,
    move: float | None = None,
) -> tuple[np.ndarray, dict[str, Any]]:
    """The px homography of a w x h frame and its meta (wp_kind, wp_size, wp_params,
    wp_homography_norm, wp_move_refpx, wp_move_target)."""
    if kind not in WP_KINDS:
        raise ValueError(f"unknown whole-picture kind {kind!r}; known: {WP_KINDS}")
    pins = dict(params or {})
    unknown = set(pins) - set(_PARAMS[kind])
    if unknown:
        raise ValueError(f"{kind} takes {_PARAMS[kind]}, not {sorted(unknown)}")
    if size is None:
        size = "large" if rng.random() < 0.5 else "own"
    if size not in SIZES:
        raise ValueError(f"unknown size {size!r}; known: {SIZES}")
    target = None
    if size == "own":
        if move is not None:
            raise ValueError("wp_move pins the mean move of a large draw only")
        p = _own(rng, kind, pins)
    else:
        p, target = _large(rng, kind, pins, move, w, h)
    h_px = _homography(kind, p, w, h)
    hn = normalized_homography(h_px, w, h)
    meta = {
        "wp_kind": kind,
        "wp_size": size,
        "wp_params": p,
        "wp_homography_norm": [float(v) for v in hn.ravel()],
        "wp_move_refpx": mean_move_refpx(hn),
        "wp_move_target": target,
    }
    return h_px, meta


FIT_TOL_REFPX = 0.01  # a target fit farther from the drawn move drops the pair


def fit_deviation_refpx(h_fit: np.ndarray, h_drawn: np.ndarray, g: int = GRID) -> float:
    """Mean |H_fit(x) - H_drawn(x)| over the cell centres, in ref-px (both normalized)."""
    c = cell_centers(g)
    d = apply_homography(np.asarray(h_fit, dtype=np.float64), c) - apply_homography(
        np.asarray(h_drawn, dtype=np.float64), c
    )
    return float(np.linalg.norm(d, axis=-1).mean() * REFPX)


def fit_deviations(meta: dict[str, Any], target_ab: Any, target_ba: Any) -> tuple[float, float]:
    """How far the homography each direction's target was fitted with lies from the drawn
    move: (A->B against H, B->A against H^-1). The area cap bounds the region's share of
    the frame, not its share of the fitted points (a moved object's destination has no
    counterpart and leaves the fit), so a region can still take the fit; its target would
    then mark the cells that kept their geometry. A fit on the move reaches about 1e-8; a
    pair above FIT_TOL_REFPX in either direction is dropped before matching
    (plans.composed_fit_filter, scripts/scorer_build_cache.py --fit-audit)."""
    hn = np.array(meta["wp_homography_norm"], dtype=np.float64).reshape(3, 3)
    return (
        fit_deviation_refpx(target_ab.homography, hn),
        fit_deviation_refpx(target_ba.homography, np.linalg.inv(hn)),
    )


def _compose(local: str, kind: str) -> Callable[..., RecipeResult]:
    fn = LOCAL_RECIPES[local][0]

    def recipe(
        base: Base,
        rng: np.random.Generator,
        twin: bool = False,
        wp_size: str | None = None,
        wp_params: dict[str, Any] | None = None,
        wp_move: float | None = None,
        wp_seed: int | None = None,
        area: float | None = None,
        **local_params: Any,
    ) -> RecipeResult:
        h, w = base.image_b.shape[:2]
        wrng = rng if wp_seed is None else np.random.default_rng(int(wp_seed))
        h_px, meta = draw_homography(wrng, kind, w, h, wp_size, wp_params, wp_move)
        if area is None:
            kept = kept_share(np.array(meta["wp_homography_norm"]).reshape(3, 3))
            drawn = log_uniform(rng, *AREA_RANGE)
            cap = area_cap(kept)
            area = min(drawn, cap)
            meta.update(area_drawn=drawn, area_cap=cap, wp_kept=kept)
        mv = homography_move(h_px)
        if twin:
            img, start = base.start_b(
                rng, local_params.get("relit"), local_params.get("relight_seed")
            )
            if img.shape[:2] != (h, w):
                raise ValueError(f"B of {base.item!r} is {img.shape[:2]}, the frame {(h, w)}")
            return RecipeResult(
                image_b=render(img, mv, border=cv2.BORDER_CONSTANT),
                truth=move_truth(base.truth, mv, w, h),
                meta={
                    **start,
                    **{k: v for k, v in meta.items() if k.startswith("wp_")},
                    "twin": True,
                },
            )
        state = rng.bit_generator.state
        res = fn(base, rng, area=float(area), **local_params)
        if (
            "area_cap" in meta
            and local in MASK_LOCALS
            and local_params.get("region") is None
            and res.meta["area_frac"] > CAP_SLACK * meta["area_cap"]
        ):
            # an object is taken up to a factor objects.AREA_TOL from the drawn area, so
            # the cap does not bound it: redo the draw on an ellipse of the capped area
            rng.bit_generator.state = state
            res = fn(base, rng, area=float(area), **{**local_params, "region": "ellipse"})
            res.meta["region_fallback"] = "object above the area cap"
        if res.image_b.shape[:2] != (h, w):
            raise ValueError(f"B of {base.item!r} is {res.image_b.shape[:2]}, the frame {(h, w)}")
        clash = set(meta) & set(res.meta)
        if clash:
            raise KeyError(f"{local} meta already holds {sorted(clash)}")
        return RecipeResult(
            image_b=render(res.image_b, mv, border=cv2.BORDER_CONSTANT),
            truth=move_truth(res.truth, mv, w, h),
            meta={**res.meta, **meta, "twin": False},
            arrays={f"pre_wp_{k}": v for k, v in res.arrays.items()},
        )

    recipe.__name__ = recipe.__qualname__ = recipe_name(local, kind).replace("+", "_plus_")
    return recipe


for _local, (_fn, _violation) in LOCAL_RECIPES.items():
    for _kind in WP_KINDS:
        register_recipe(recipe_name(_local, _kind), violation=_violation)(_compose(_local, _kind))
