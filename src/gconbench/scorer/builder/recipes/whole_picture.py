"""Whole-picture recipes: B moved by one homography (shift, zoom, rotation, perspective tilt).

The best-fit homography recovers the transform. Its residual is zero, so
the local target is zero. Cells that move out of the frame carry no loss
(``targets.py``). Padding outside the source frame is black.

All transforms act about the frame centre in native px, so a rotation is a true
rotation of the picture whatever its aspect.

* ``wp_shift``   translation of ``shift`` ref-px (log-uniform in SHIFT_RANGE) in a
                 uniform direction ``direction_deg``
* ``wp_zoom``    isotropic scale ``scale`` (|s - 1| log-uniform in ZOOM_RANGE, in or out)
* ``wp_rotate``  rotation by ``angle_deg`` (|angle| log-uniform in ROTATE_DEG_RANGE)
* ``wp_tilt``    the image of a camera turned by ``angle_deg`` (|angle| log-uniform in
                 TILT_DEG_RANGE) about an in-plane axis at ``axis_deg``, focal length
                 ``focal`` x the frame width (uniform in FOCAL_RANGE): H = K R K^-1

The meta records the normalized homography (``homography_norm``, row-major) and the
whole-picture move it makes (``move_refpx``: mean |H(x) - x| over the cell centres,
the readout's definition).
"""

from __future__ import annotations

import math

import cv2
import numpy as np

from gconbench.scorer.builder.core import Base, RecipeResult
from gconbench.scorer.builder.displace import (
    apply_move,
    homography_move,
    mean_move_refpx,
    normalized_homography,
)
from gconbench.scorer.builder.regions import log_uniform
from gconbench.scorer.builder.registry import register_recipe
from gconbench.scorer.grid import REFPX

SHIFT_RANGE = (0.5, 48.0)  # ref-px
ZOOM_RANGE = (0.0025, 0.2)  # |s - 1|
ROTATE_DEG_RANGE = (0.15, 12.0)
TILT_DEG_RANGE = (0.3, 12.0)
FOCAL_RANGE = (0.6, 1.4)  # x frame width


def _signed(rng: np.random.Generator, lo: float, hi: float) -> float:
    m = log_uniform(rng, lo, hi)
    return m if rng.random() < 0.5 else -m


def _about_centre(m: np.ndarray, w: int, h: int) -> np.ndarray:
    c = np.array([[1.0, 0.0, w / 2.0], [0.0, 1.0, h / 2.0], [0.0, 0.0, 1.0]])
    return c @ m @ np.linalg.inv(c)


def _moved(base: Base, img: np.ndarray, h_px: np.ndarray, meta: dict) -> RecipeResult:
    h, w = img.shape[:2]
    move = homography_move(h_px)
    hn = normalized_homography(h_px, w, h)
    meta.update(
        whole_picture=True,
        homography_norm=[float(v) for v in hn.ravel()],
        move_refpx=mean_move_refpx(hn),
    )
    return apply_move(base, img, move, meta, border=cv2.BORDER_CONSTANT)


@register_recipe("wp_shift", violation=None)
def wp_shift(
    base: Base,
    rng: np.random.Generator,
    shift: float | None = None,
    direction_deg: float | None = None,
    relit: bool | None = None,
    relight_seed: int | None = None,
) -> RecipeResult:
    img, meta = base.start_b(rng, relit, relight_seed)
    h, w = img.shape[:2]
    m = log_uniform(rng, *SHIFT_RANGE) if shift is None else float(shift)
    ang = float(rng.uniform(0.0, 360.0)) if direction_deg is None else float(direction_deg)
    t = math.radians(ang)
    # m ref-px = m / 256 normalized = m / 256 * (W/2, H/2) px along (x, y)
    dx, dy = m / REFPX * math.cos(t) * w / 2.0, m / REFPX * math.sin(t) * h / 2.0
    meta.update(shift_refpx=m, direction_deg=ang, shift_px=[dx, dy])
    return _moved(base, img, np.array([[1.0, 0.0, dx], [0.0, 1.0, dy], [0.0, 0.0, 1.0]]), meta)


@register_recipe("wp_zoom", violation=None)
def wp_zoom(
    base: Base,
    rng: np.random.Generator,
    scale: float | None = None,
    relit: bool | None = None,
    relight_seed: int | None = None,
) -> RecipeResult:
    img, meta = base.start_b(rng, relit, relight_seed)
    h, w = img.shape[:2]
    s = 1.0 + _signed(rng, *ZOOM_RANGE) if scale is None else float(scale)
    meta.update(scale=s)
    return _moved(base, img, _about_centre(np.diag([s, s, 1.0]), w, h), meta)


@register_recipe("wp_rotate", violation=None)
def wp_rotate(
    base: Base,
    rng: np.random.Generator,
    angle_deg: float | None = None,
    relit: bool | None = None,
    relight_seed: int | None = None,
) -> RecipeResult:
    img, meta = base.start_b(rng, relit, relight_seed)
    h, w = img.shape[:2]
    a = _signed(rng, *ROTATE_DEG_RANGE) if angle_deg is None else float(angle_deg)
    co, si = math.cos(math.radians(a)), math.sin(math.radians(a))
    meta.update(angle_deg=a)
    rot = np.array([[co, -si, 0.0], [si, co, 0.0], [0.0, 0.0, 1.0]])
    return _moved(base, img, _about_centre(rot, w, h), meta)


def tilt_homography(w: int, h: int, angle_deg: float, axis_deg: float, focal: float) -> np.ndarray:
    """K R K^-1 of a camera turned by ``angle_deg`` about the in-plane axis at
    ``axis_deg``, principal point at the frame centre, focal ``focal`` x W (px)."""
    f = focal * w
    k = np.array([[f, 0.0, w / 2.0], [0.0, f, h / 2.0], [0.0, 0.0, 1.0]])
    ax = np.array([math.cos(math.radians(axis_deg)), math.sin(math.radians(axis_deg)), 0.0])
    r, _ = cv2.Rodrigues(ax * math.radians(angle_deg))
    m = k @ r @ np.linalg.inv(k)
    return m / m[2, 2]


@register_recipe("wp_tilt", violation=None)
def wp_tilt(
    base: Base,
    rng: np.random.Generator,
    angle_deg: float | None = None,
    axis_deg: float | None = None,
    focal: float | None = None,
    relit: bool | None = None,
    relight_seed: int | None = None,
) -> RecipeResult:
    img, meta = base.start_b(rng, relit, relight_seed)
    h, w = img.shape[:2]
    a = _signed(rng, *TILT_DEG_RANGE) if angle_deg is None else float(angle_deg)
    ax = float(rng.uniform(0.0, 180.0)) if axis_deg is None else float(axis_deg)
    f = float(rng.uniform(*FOCAL_RANGE)) if focal is None else float(focal)
    meta.update(angle_deg=a, axis_deg=ax, focal=f)
    return _moved(base, img, tilt_homography(w, h, a, ax, f), meta)
