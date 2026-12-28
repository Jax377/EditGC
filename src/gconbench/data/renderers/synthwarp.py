"""Deterministic synthetic image warps for calibration controls.

The geometry-consistency metric needs a labeled set where the TRUE relationship
is known, to measure separation (does it tell preserved from broken?) and
monotonicity (does it rise with the amount of breakage?). A generative editor
cannot give this: the realised geometry change is unknown until measured. A
deterministic warp can, because severity is a single knob.

  - GEOMETRIC families break scene geometry by a known amount. They are the
    NEGATIVE controls: a geometry metric SHOULD fire, monotonically in severity.
  - PHOTOMETRIC families change appearance only (brightness, colour, noise) and
    leave every pixel where it was. They are the POSITIVE controls: a geometry
    metric should stay at its noise floor; only appearance metrics should move.

Every family is the identity at ``severity == 0`` (the floor anchor) and is
deterministic, so a severity ladder is a reproducible monotonicity curve. Pure
numpy: a small bilinear sampler does the geometric remaps, so the generation
path takes on no OpenCV/SciPy dependency.
"""

from __future__ import annotations

import math

import numpy as np
from PIL import Image


def _sample_bilinear(img: np.ndarray, sx: np.ndarray, sy: np.ndarray) -> np.ndarray:
    """Sample ``img`` (H,W,3 float) at source coords ``sx,sy`` (edge-clamped)."""
    h, w = img.shape[:2]
    x0 = np.floor(sx).astype(np.int64)
    y0 = np.floor(sy).astype(np.int64)
    wx = (sx - x0)[..., None]
    wy = (sy - y0)[..., None]
    x0c, x1c = np.clip(x0, 0, w - 1), np.clip(x0 + 1, 0, w - 1)
    y0c, y1c = np.clip(y0, 0, h - 1), np.clip(y0 + 1, 0, h - 1)
    ia, ib = img[y0c, x0c], img[y0c, x1c]
    ic, idd = img[y1c, x0c], img[y1c, x1c]
    top = ia * (1 - wx) + ib * wx
    bot = ic * (1 - wx) + idd * wx
    return top * (1 - wy) + bot * wy


def _grid(h: int, w: int):
    yy, xx = np.mgrid[0:h, 0:w]
    return xx.astype(np.float64), yy.astype(np.float64)


def _solve_homography(src_pts, dst_pts) -> np.ndarray:
    """3x3 homography mapping dst pixel coords back to src coords (for sampling)."""
    rows = []
    for (xs, ys), (xd, yd) in zip(src_pts, dst_pts, strict=True):
        rows.append([xd, yd, 1, 0, 0, 0, -xs * xd, -xs * yd, -xs])
        rows.append([0, 0, 0, xd, yd, 1, -ys * xd, -ys * yd, -ys])
    _, _, vh = np.linalg.svd(np.asarray(rows, dtype=np.float64))
    return vh[-1].reshape(3, 3)


# --- geometric families (negative controls) --------------------------------


def _homography_tilt(img, severity, seed):
    h, w = img.shape[:2]
    d = severity * 0.25 * w  # pull the top edge inward -> keystone / camera tilt
    src = [(0, 0), (w - 1, 0), (w - 1, h - 1), (0, h - 1)]
    dst = [(d, 0), (w - 1 - d, 0), (w - 1, h - 1), (0, h - 1)]
    hmat = _solve_homography(src, dst)
    xx, yy = _grid(h, w)
    p = np.stack([xx, yy, np.ones_like(xx)], axis=-1) @ hmat.T
    return _sample_bilinear(img, p[..., 0] / p[..., 2], p[..., 1] / p[..., 2])


def _radial(img, severity, sign):
    h, w = img.shape[:2]
    cx, cy = (w - 1) / 2.0, (h - 1) / 2.0
    xx, yy = _grid(h, w)
    dx, dy = xx - cx, yy - cy
    maxr2 = cx * cx + cy * cy
    scale = 1.0 + sign * severity * 0.5 * (dx * dx + dy * dy) / maxr2
    return _sample_bilinear(img, cx + dx * scale, cy + dy * scale)


def _barrel(img, severity, seed):
    return _radial(img, severity, +1.0)


def _pincushion(img, severity, seed):
    return _radial(img, severity, -1.0)


def _rotate(img, severity, seed):
    h, w = img.shape[:2]
    cx, cy = (w - 1) / 2.0, (h - 1) / 2.0
    a = math.radians(severity * 20.0)
    xx, yy = _grid(h, w)
    dx, dy = xx - cx, yy - cy
    return _sample_bilinear(
        img, cx + dx * math.cos(a) + dy * math.sin(a), cy - dx * math.sin(a) + dy * math.cos(a)
    )


def _scale_zoom(img, severity, seed):
    h, w = img.shape[:2]
    cx, cy = (w - 1) / 2.0, (h - 1) / 2.0
    z = 1.0 + severity * 0.4
    xx, yy = _grid(h, w)
    return _sample_bilinear(img, cx + (xx - cx) / z, cy + (yy - cy) / z)


def _shear(img, severity, seed):
    h, w = img.shape[:2]
    cy = (h - 1) / 2.0
    k = severity * 0.4
    xx, yy = _grid(h, w)
    return _sample_bilinear(img, xx - k * (yy - cy), yy)


def _swirl(img, severity, seed):
    h, w = img.shape[:2]
    cx, cy = (w - 1) / 2.0, (h - 1) / 2.0
    xx, yy = _grid(h, w)
    dx, dy = xx - cx, yy - cy
    r = np.sqrt(dx * dx + dy * dy)
    maxr = math.sqrt(cx * cx + cy * cy)
    ang = math.radians(severity * 120.0) * np.clip(1.0 - r / maxr, 0.0, 1.0)
    ca, sa = np.cos(ang), np.sin(ang)
    return _sample_bilinear(img, cx + dx * ca + dy * sa, cy - dx * sa + dy * ca)


# --- photometric families (positive controls) ------------------------------


def _brightness(img, severity, seed):
    return img * (1.0 + severity * 0.7)


def _contrast(img, severity, seed):
    return (img - 127.5) * (1.0 + severity * 0.9) + 127.5


def _gamma(img, severity, seed):
    return 255.0 * np.power(np.clip(img / 255.0, 0.0, 1.0), 1.0 / (1.0 + severity * 1.5))


def _hsv_op(img, fn):
    hsv = np.asarray(Image.fromarray(np.clip(img, 0, 255).astype(np.uint8)).convert("HSV")).astype(
        np.float64
    )
    fn(hsv)
    rgb = Image.fromarray(np.clip(hsv, 0, 255).astype(np.uint8), mode="HSV").convert("RGB")
    return np.asarray(rgb).astype(np.float64)


def _hue(img, severity, seed):
    return _hsv_op(
        img, lambda hsv: hsv.__setitem__((..., 0), (hsv[..., 0] + severity * 120.0) % 256.0)
    )


def _saturation(img, severity, seed):
    return _hsv_op(
        img, lambda hsv: hsv.__setitem__((..., 1), np.clip(hsv[..., 1] * (1.0 + severity), 0, 255))
    )


def _grayscale(img, severity, seed):
    gray = img @ np.array([0.299, 0.587, 0.114])
    return img * (1.0 - severity) + gray[..., None] * severity


def _gauss_noise(img, severity, seed):
    rng = np.random.default_rng(seed * 1_000_003 + round(severity * 10_000))
    return img + rng.normal(0.0, severity * 40.0, size=img.shape)


_GEOMETRIC = {
    "homography_tilt": _homography_tilt,
    "barrel": _barrel,
    "pincushion": _pincushion,
    "rotate": _rotate,
    "scale_zoom": _scale_zoom,
    "shear": _shear,
    "swirl": _swirl,
}
_PHOTOMETRIC = {
    "brightness": _brightness,
    "contrast": _contrast,
    "gamma": _gamma,
    "hue": _hue,
    "saturation": _saturation,
    "grayscale": _grayscale,
    "gauss_noise": _gauss_noise,
}
FAMILY_POLARITY: dict[str, str] = {
    **{k: "negative" for k in _GEOMETRIC},  # geometry broken: metric should fire
    **{k: "positive" for k in _PHOTOMETRIC},  # geometry preserved: metric should not
}
FAMILIES: list[str] = sorted(FAMILY_POLARITY)


def family_polarity(family: str) -> str:
    """``"negative"`` (geometry broken), ``"positive"`` (preserved), or ``"unknown"``."""
    return FAMILY_POLARITY.get(family, "unknown")


def apply_warp(arr: np.ndarray, family: str, severity: float, *, seed: int = 0) -> np.ndarray:
    """Apply one warp family at ``severity`` to an (H,W,3) uint8 image.

    ``severity == 0`` returns a bit-exact copy (the identity floor anchor).
    Raises ``KeyError`` for an unknown family.
    """
    arr = np.asarray(arr)
    if arr.ndim != 3 or arr.shape[2] != 3:
        raise ValueError(f"expected (H, W, 3) image, got {arr.shape}")
    severity = float(severity)
    if severity == 0.0:
        return arr.copy()
    fn = _GEOMETRIC.get(family) or _PHOTOMETRIC.get(family)
    if fn is None:
        raise KeyError(f"unknown warp family {family!r}; known: {FAMILIES}")
    out = fn(arr.astype(np.float64), severity, seed)
    return np.clip(out, 0.0, 255.0).astype(np.uint8)


__all__ = ["FAMILIES", "FAMILY_POLARITY", "apply_warp", "family_polarity"]
