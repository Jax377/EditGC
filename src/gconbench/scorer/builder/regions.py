"""Shared rectangle, ellipse and donor crop geometry for the mask recipes."""

from __future__ import annotations

import math

import cv2
import numpy as np

MARGIN_FRAC = 0.05  # every region keeps 5 % of W (x) and H (y) away from every border
ASPECT_RANGE = (0.5, 2.0)  # (w_box / W) / (h_box / H), drawn log-uniform
AREA_RANGE = (0.003, 0.25)  # training draw of the target area fraction, log-uniform
DONOR_SCALE = (0.5, 1.0)


def log_uniform(rng: np.random.Generator, lo: float, hi: float) -> float:
    return float(math.exp(rng.uniform(math.log(lo), math.log(hi))))


def place_box(
    w: int, h: int, box_area_frac: float, aspect: float, ux: float, uy: float
) -> tuple[int, int, int, int]:
    """(x0, y0, bw, bh) of a box of ``box_area_frac`` x W x H and the given aspect,
    placed uniformly (ux, uy in [0, 1]) inside the frame minus the margin. The aspect
    is clipped to what fits."""
    mx, my = round(MARGIN_FRAC * w), round(MARGIN_FRAC * h)
    fw, fh = (w - 2 * mx) / w, (h - 2 * my) / h
    lo = box_area_frac / fh**2  # bh <= fh * h
    hi = fw**2 / box_area_frac  # bw <= fw * w
    if lo > hi:
        raise ValueError(f"a box of area {box_area_frac:.3f} does not fit {w}x{h}")
    aspect = min(max(aspect, lo), hi)
    bw = max(1, min(w - 2 * mx, round(math.sqrt(box_area_frac * aspect) * w)))
    bh = max(1, min(h - 2 * my, round(math.sqrt(box_area_frac / aspect) * h)))
    x0 = mx + round(ux * (w - bw - 2 * mx))
    y0 = my + round(uy * (h - bh - 2 * my))
    return x0, y0, bw, bh


def box_mask(w: int, h: int, box: tuple[int, int, int, int]) -> np.ndarray:
    x0, y0, bw, bh = box
    m = np.zeros((h, w), dtype=bool)
    m[y0 : y0 + bh, x0 : x0 + bw] = True
    return m


def ellipse_mask(w: int, h: int, box: tuple[int, int, int, int]) -> np.ndarray:
    """Pixel centres inside the ellipse inscribed in ``box``, as a frame-sized mask."""
    x0, y0, bw, bh = box
    yy, xx = np.mgrid[0:bh, 0:bw].astype(np.float64)
    a, b = bw / 2.0, bh / 2.0
    inside = ((xx + 0.5 - a) / a) ** 2 + ((yy + 0.5 - b) / b) ** 2 <= 1.0
    m = np.zeros((h, w), dtype=bool)
    m[y0 : y0 + bh, x0 : x0 + bw] = inside
    return m


def donor_patch(
    donor: np.ndarray, pw: int, ph: int, scale: float, ux: float, uy: float
) -> np.ndarray:
    """A crop of ``donor`` with pixel aspect pw/ph, ``scale`` x the largest that fits,
    at (ux, uy) in [0, 1], resized to (ph, pw)."""
    dh, dw = donor.shape[:2]
    r = pw / ph
    cw, ch = (dw, dw / r) if dw / r <= dh else (dh * r, dh)
    cw, ch = max(1, round(cw * scale)), max(1, round(ch * scale))
    sx, sy = round(ux * (dw - cw)), round(uy * (dh - ch))
    crop = np.ascontiguousarray(donor[sy : sy + ch, sx : sx + cw])
    interp = cv2.INTER_AREA if cw > pw else cv2.INTER_LINEAR
    return cv2.resize(crop, (pw, ph), interpolation=interp)
