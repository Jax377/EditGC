"""Shared ground-truth I/O for dataset adapters.

Adapters read native GT rasters (HDF5, NPZ, EXR) that ``ArrayRef`` cannot point
at directly: ``ArrayRef.path`` must be a data-root-relative POSIX path to a file
on disk, and metrics load it with a plain ``np.load``. This module
centralizes the conversion (native raster -> canonical ``.npy`` + ``ArrayRef``)
and the per-dataset gotchas (HDR tonemap, ray-distance -> planar Z, axis flips)
in one tested place so every adapter applies them identically. Getting any of
these wrong produces plausible-but-wrong GT that a vs-GT metric cannot catch (it
just reports a larger error), the schema-drift bug class rules 13/14 warn about.

The math helpers are pure (no torch, no disk) so they unit-test on a known pixel.
"""

from __future__ import annotations

import numpy as np
from PIL import Image

from gconbench.schema import ArrayRef, ImageRef
from gconbench.utils.hashing import sha256_file
from gconbench.utils.paths import relative_path_problem, resolve_in_data

_EPS = 1e-8


def ray_to_planar_z(ray: np.ndarray, fx: float, fy: float, cx: float, cy: float) -> np.ndarray:
    """Convert per-pixel ray distance (camera-center Euclidean) to planar Z.

    Hypersim ``depth_meters`` is the distance from the camera center along the
    pixel ray, NOT the Z coordinate a monocular depth net predicts. The
    conversion divides by the ray-direction norm:
    ``Z = ray / sqrt(1 + ((u-cx)/fx)^2 + ((v-cy)/fy)^2)``. Skipping it inflates
    depth by up to ~23% at the image corners. HoliCity depth is already planar
    Z, so it must NOT pass through here.
    """
    ray = np.asarray(ray, dtype=np.float32)
    if ray.ndim != 2:
        raise ValueError(f"ray must be (H, W), got {ray.shape}")
    h, w = ray.shape
    yy, xx = np.mgrid[0:h, 0:w]
    dx = (xx - cx) / fx
    dy = (yy - cy) / fy
    return (ray / np.sqrt(1.0 + dx * dx + dy * dy)).astype(np.float32)


def hypersim_normals_to_opencv(normals: np.ndarray) -> np.ndarray:
    """Flip Hypersim camera-frame normals (x right, y up, z back) to OpenCV.

    OpenCV camera frame is x right, y down, z forward, so negate the y and z
    components. Returns a copy; the input is not mutated.
    """
    n = np.asarray(normals, dtype=np.float32).copy()
    if n.shape[-1] != 3:
        raise ValueError(f"normals last axis must be 3, got {n.shape}")
    n[..., 1] *= -1.0
    n[..., 2] *= -1.0
    return n


# Frame-neutral alias: HoliCity and Hypersim both store OpenGL camera-frame
# normals (x right, y up, z back), and the OpenGL -> OpenCV flip (negate y, z) is
# the same for both. Verified on HoliCity to 0.08 deg median angular error
# against depth-derived ground truth.
opengl_cam_normals_to_opencv = hypersim_normals_to_opencv


def tonemap_hdr(
    rgb_linear: np.ndarray,
    percentile: float = 90.0,
    target: float = 0.8,
    gamma: float = 2.2,
) -> np.ndarray:
    """Tonemap a linear HDR image to an 8-bit sRGB array.

    Scales luminance so the ``percentile`` brightest pixel maps to ``target``,
    clips to [0, 1], applies a ``1/gamma`` curve, returns ``uint8``. Hypersim
    ``color`` and multilum EXRs are linear HDR (values well above 1) and must be
    tonemapped before any RGB estimator sees them.
    """
    rgb = np.clip(np.asarray(rgb_linear, dtype=np.float32), 0.0, None)
    lum = rgb.mean(axis=-1) if rgb.ndim == 3 else rgb
    s = float(np.percentile(lum, percentile))
    scale = (target / s) if s > _EPS else 1.0
    out = np.clip(rgb * scale, 0.0, 1.0) ** (1.0 / gamma)
    return np.clip(out * 255.0 + 0.5, 0.0, 255.0).astype(np.uint8)


def _check_rel(rel_path: str, suffix: str) -> str:
    rel = str(rel_path)
    problem = relative_path_problem(rel)
    if problem is not None:
        raise ValueError(f"unsafe GT path {rel!r}: {problem} (use POSIX, data-root-relative)")
    if not rel.endswith(suffix):
        raise ValueError(f"GT path {rel!r} must end with {suffix!r}")
    return rel


def write_npy_arrayref(arr: np.ndarray, rel_path: str, unit: str | None = None) -> ArrayRef:
    """Write ``arr`` as ``.npy`` under the data root and return its ``ArrayRef``.

    ``rel_path`` is data-root-relative POSIX and must end with ``.npy``. The
    returned ``ArrayRef`` carries the on-disk ``sha256``, ``shape``, ``dtype``,
    and ``unit`` so a metric can ``np.load`` it and the validator can hash-check
    it. NaN is a legal value (e.g. sky/invalid depth); it is preserved.
    """
    rel = _check_rel(rel_path, ".npy")
    arr = np.ascontiguousarray(arr)
    dst = resolve_in_data(rel)
    dst.parent.mkdir(parents=True, exist_ok=True)
    # dst already ends with .npy, so np.save writes exactly this path (no double ext).
    np.save(dst, arr)
    return ArrayRef(
        path=rel,
        sha256=sha256_file(dst),
        shape=tuple(int(x) for x in arr.shape),
        dtype=str(arr.dtype),
        unit=unit,
    )


def imageref_for_existing(rel_path: str, colorspace: str = "sRGB") -> ImageRef:
    """Build an ``ImageRef`` for an image file that already exists on disk.

    Used when an adapter references a source image in place (e.g. a HoliCity
    jpg) rather than rewriting it. Reads the dimensions and channel count and
    hashes the file. Does not copy or transcode.
    """
    rel = _check_rel(rel_path, "")
    p = resolve_in_data(rel)
    with Image.open(p) as im:
        w, h = im.size
        bands = len(im.getbands())
    return ImageRef(
        path=rel,
        sha256=sha256_file(p),
        height=int(h),
        width=int(w),
        channels=int(bands),
        colorspace=colorspace,  # type: ignore[arg-type]
    )


def write_png_imageref(arr_uint8: np.ndarray, rel_path: str, colorspace: str = "sRGB") -> ImageRef:
    """Write an 8-bit array as a PNG under the data root and return its ``ImageRef``.

    Used for derived RGB inputs that do not exist as a file yet (e.g. a
    tonemapped Hypersim ``color`` frame). ``rel_path`` must end with ``.png``.
    """
    rel = _check_rel(rel_path, ".png")
    dst = resolve_in_data(rel)
    dst.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.asarray(arr_uint8, dtype=np.uint8)).save(dst, "PNG")
    return imageref_for_existing(rel, colorspace)


__all__ = [
    "hypersim_normals_to_opencv",
    "imageref_for_existing",
    "opengl_cam_normals_to_opencv",
    "ray_to_planar_z",
    "tonemap_hdr",
    "write_npy_arrayref",
    "write_png_imageref",
]
