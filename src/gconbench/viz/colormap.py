"""Shared colormap + normalization helpers for diagnostic rendering.

Both the viewer's on-the-fly diff endpoint (``viewer/server.py``) and the
offline diagnostics precompute CLI (``eval/diagnostics_cli.py``) turn a scalar
``H x W`` field (a pixel delta, a depth map, an edge-probability map, a line-
distance field) into a Turbo-coloured PNG. Keeping the lookup table and the
encode path in one place means those two code paths produce identical colours
for the same input.

Pure numpy + Pillow, no torch: this is importable from the torch-free viewer.
"""

from __future__ import annotations

import io

import numpy as np
from PIL import Image


def _build_turbo_lut() -> np.ndarray:
    """Approximation of Google's Turbo colormap. 256 RGB entries, uint8.

    Polynomial fit (Mikhailov 2019, public-domain). This is the exact same
    polynomial the viewer's diff endpoint used, lifted here so both share it.
    """
    t = np.linspace(0.0, 1.0, 256, dtype=np.float64)
    r = 34.61 + t * (1172.33 - t * (10793.56 - t * (33300.12 - t * (38394.49 - t * 14825.05))))
    g = 23.31 + t * (557.33 + t * (1225.33 - t * (3574.96 - t * (1073.77 + t * 707.56))))
    b = 27.2 + t * (3211.1 - t * (15327.97 - t * (27814.0 - t * (22569.18 - t * 6838.66))))
    return np.clip(np.stack([r, g, b], axis=1), 0, 255).astype(np.uint8)


_TURBO_LUT: np.ndarray | None = None


def turbo_lut() -> np.ndarray:
    """Cached 256x3 uint8 Turbo lookup table."""
    global _TURBO_LUT
    if _TURBO_LUT is None:
        _TURBO_LUT = _build_turbo_lut()
    return _TURBO_LUT


def robust_range(arr: np.ndarray, lo: float = 2.0, hi: float = 98.0) -> tuple[float, float]:
    """Return (low, high) percentile values, NaN-safe.

    Clipping to robust percentiles instead of min/max keeps a few outlier
    pixels from washing out the whole map. Returns ``(0, 1)`` if the array is
    all-NaN or degenerate so callers can divide safely.
    """
    finite = arr[np.isfinite(arr)]
    if finite.size == 0:
        return 0.0, 1.0
    plo = float(np.percentile(finite, lo))
    phi = float(np.percentile(finite, hi))
    if phi <= plo:
        phi = plo + 1e-6
    return plo, phi


def normalize_to_01(arr: np.ndarray, lo: float, hi: float) -> np.ndarray:
    """Map ``arr`` into [0, 1] using the explicit (lo, hi) range; NaN -> 0."""
    out = (arr.astype(np.float32) - lo) / (hi - lo)
    out = np.clip(out, 0.0, 1.0)
    return np.nan_to_num(out, nan=0.0)


def apply_colormap(arr01: np.ndarray, lut: np.ndarray | None = None) -> np.ndarray:
    """Map a float array in [0, 1] to an ``(H, W, 3)`` uint8 RGB image via Turbo."""
    if lut is None:
        lut = turbo_lut()
    idx = np.clip(np.rint(arr01 * 255.0), 0, 255).astype(np.uint8)
    return lut[idx]


def heatmap_png(
    field: np.ndarray,
    *,
    lo: float | None = None,
    hi: float | None = None,
    robust: tuple[float, float] = (2.0, 98.0),
) -> bytes:
    """Render a scalar ``H x W`` field to a Turbo PNG.

    When ``lo``/``hi`` are given they fix the normalization range (use this to
    share one range across an input/output pair so the two heatmaps are
    directly comparable). Otherwise a robust percentile range of ``field`` is
    used.
    """
    if lo is None or hi is None:
        lo, hi = robust_range(field, *robust)
    arr01 = normalize_to_01(field, lo, hi)
    return encode_png(apply_colormap(arr01))


def normals_to_rgb(normals: np.ndarray) -> np.ndarray:
    """Encode unit surface normals as an ``(H, W, 3)`` uint8 image (n*0.5+0.5).

    Accepts ``(3, H, W)`` or ``(H, W, 3)``. Non-finite entries render black.
    """
    n = np.asarray(normals, dtype=np.float32)
    if n.ndim == 3 and n.shape[0] == 3:
        n = np.transpose(n, (1, 2, 0))
    # Mask BEFORE the clip: clipping maps +/-inf to saturated colour first,
    # which is indistinguishable from a real axis-aligned normal. Any pixel
    # with a non-finite component renders black, as documented.
    finite_px = np.isfinite(n).all(axis=-1, keepdims=True)
    rgb = np.clip(np.nan_to_num(n, nan=0.0, posinf=0.0, neginf=0.0) * 0.5 + 0.5, 0.0, 1.0)
    rgb = np.where(finite_px, rgb, 0.0)
    return (rgb * 255.0).astype(np.uint8)


def encode_png(rgb_uint8: np.ndarray) -> bytes:
    """PNG-encode an ``(H, W, 3)`` uint8 RGB array."""
    img = Image.fromarray(np.ascontiguousarray(rgb_uint8), mode="RGB")
    buf = io.BytesIO()
    img.save(buf, format="PNG", compress_level=4)
    return buf.getvalue()


__all__ = [
    "apply_colormap",
    "encode_png",
    "heatmap_png",
    "normalize_to_01",
    "normals_to_rgb",
    "robust_range",
    "turbo_lut",
]
