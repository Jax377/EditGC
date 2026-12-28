"""Frame crops made before an editor's model runs, and the box of A a pair is compared on.

Measured 2026-10-19 (docs/editor_alignment.md): Gemini fits the input into a fixed size
bucket by scale-to-cover and centre crop, so nb-pro's model receives only part of A
(1500x1000 -> 1264x848: 4.72 px cut on each side). That part is an exact function of
the two sizes. Compare the images over the part of A that the model
received (ADR 0002).

The whole-pixel crop of A leaves a sub-pixel zoom where the box does not fall on pixel
edges (Hypersim 1024x768 -> 1200x896: rows 1.707 to 766.293, a residual the GeoWarp
metric measures at 7.5 times its floor spread). ``exact_alignment`` takes a
whole-pixel crop of A inside the box. It resamples B once over the corresponding
sub-pixel box (``resample_box``).

Nothing here changes a pair by itself; callers decide where the box is applied.
"""

from __future__ import annotations

import math

from PIL import Image

Box = tuple[float, float, float, float]  # x0, y0, x1, y1 in A's pixels

# Providers measured to cover-crop the input into a size bucket (2026-10-19).
COVER_CROP_PROVIDERS = frozenset({"vertex_gemini_nano_banana_pro"})
# An output whose aspect ratio is further than this from the input's left the input's
# bucket: a recomposition by the model (multilum: 4:3 and 16:9 returns for 3:2 inputs,
# 11 % and 19 % off), never aligned. The 3:2 bucket itself is 0.6 % off.
BUCKET_AR_TOLERANCE = 0.01


def cover_crop_box(in_w: int, in_h: int, out_w: int, out_h: int) -> Box:
    """The box of an ``in_w`` x ``in_h`` image that scale-to-cover plus centre crop keeps."""
    s = max(out_w / in_w, out_h / in_h)
    cw, ch = out_w / s, out_h / s
    x0, y0 = (in_w - cw) / 2, (in_h - ch) / 2
    return (x0, y0, x0 + cw, y0 + ch)


def service_crop_box(provider_id: str, in_w: int, in_h: int, out_w: int, out_h: int) -> Box | None:
    """The box of A the provider's model received, or None when the whole of A was sent."""
    if provider_id not in COVER_CROP_PROVIDERS:
        return None
    if abs((out_w / out_h) / (in_w / in_h) - 1) > BUCKET_AR_TOLERANCE:
        return None
    box = cover_crop_box(in_w, in_h, out_w, out_h)
    if crop_pixels(box) == (0, 0, in_w, in_h):
        return None
    return box


def crop_pixels(box: Box) -> tuple[int, int, int, int]:
    """The whole-pixel box nearest to ``box`` (each edge rounded)."""
    return tuple(round(v) for v in box)  # type: ignore[return-value]


def crop_to_box(img: Image.Image, box: Box) -> Image.Image:
    """A restricted to ``box``: the nearest whole-pixel crop, A's pixels not resampled."""
    return img.crop(crop_pixels(box))


# All metrics see the result of this single output resampling.
RESAMPLE_FILTER = Image.Resampling.LANCZOS
_EDGE_EPS = 1e-9  # a box edge this close to a pixel edge counts as on it
_BOX_DECIMALS = 6


def exact_alignment(box: Box, out_w: int, out_h: int) -> tuple[tuple[int, int, int, int], Box]:
    """The exact alignment for a service crop ``box`` of A returned as ``out_w`` x ``out_h``.

    Returns ``(crop, out_box)``: ``crop`` is the largest whole-pixel box of A inside
    ``box`` (each edge rounded inward, so A is never resampled and no pixel the model did
    not receive is compared), and ``out_box`` is the box of B, in B's pixel-edge
    coordinates, that shows exactly ``crop``. B covers ``box``, so ``out_box`` lies
    inside B. Hypersim 1024x768 -> 1200x896: ``(0, 2, 1024, 766)`` and
    ``(0, 0.34375, 1200, 895.65625)``.
    """
    x0, y0, x1, y1 = box
    crop = (
        math.ceil(x0 - _EDGE_EPS),
        math.ceil(y0 - _EDGE_EPS),
        math.floor(x1 + _EDGE_EPS),
        math.floor(y1 + _EDGE_EPS),
    )
    sx, sy = out_w / (x1 - x0), out_h / (y1 - y0)
    raw = (
        (crop[0] - x0) * sx,
        (crop[1] - y0) * sy,
        out_w - (x1 - crop[2]) * sx,
        out_h - (y1 - crop[3]) * sy,
    )
    lim = (out_w, out_h, out_w, out_h)
    out_box = tuple(  # "+ 0.0" turns a -0.0 left by float noise into 0.0
        min(max(round(v, _BOX_DECIMALS), 0.0), float(m)) + 0.0
        for v, m in zip(raw, lim, strict=True)
    )
    return crop, out_box  # type: ignore[return-value]


def resample_box(img: Image.Image, box: Box) -> Image.Image:
    """``img`` resampled over the sub-pixel ``box`` back to its own size, in one step."""
    return img.resize(img.size, RESAMPLE_FILTER, box=tuple(box))


__all__ = [
    "BUCKET_AR_TOLERANCE",
    "COVER_CROP_PROVIDERS",
    "RESAMPLE_FILTER",
    "Box",
    "cover_crop_box",
    "crop_pixels",
    "crop_to_box",
    "exact_alignment",
    "resample_box",
    "service_crop_box",
]
