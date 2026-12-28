"""Ground-truth depth+pose forward warp: real, measurable geometric negatives.

The calibration controls have a gap that ``synthwarp`` cannot fill. ``synthwarp``
negatives are *synthetic* distortions (a homography, a barrel bow) whose severity
is a made-up knob, and model edits are *unmeasurable* (a generative editor's
realised geometry change is unknown). Hypersim gives the missing third thing: a
real, photorealistic image with EXACT per-pixel depth and camera pose, so the
geometry change between two viewpoints of one scene is physically real AND
exactly known.

This renderer forward-warps a source frame's pixels into a different camera pose
using its GT planar-Z depth and the relative camera transform (both in the OpenCV
convention the adapters already emit). To get a *fine* severity ladder (Hypersim's
consecutive frames are ~39 deg apart, far too coarse), it interpolates the camera
pose by a continuous fraction ``alpha`` of the real frame-to-frame motion:
``alpha == 0`` is the identity (zero geometry change, the floor anchor) and larger
``alpha`` is a larger, still-physically-real viewpoint change. The measured
per-pixel reprojection displacement (median, in pixels) is the true magnitude that
feeds the same separation/monotonicity report as ``synthwarp``'s ``warp_magnitude``.

Pure numpy, deterministic, no torch and no disk: a z-buffered forward splat does
the remap and the pose math is a closed-form Rodrigues interpolation, so the whole
thing unit-tests on a known plane.
"""

from __future__ import annotations

import math

import numpy as np

_EPS = 1e-8


def _split_rt(rt: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Split a 3x4 world->cam ``Rt`` into ``R`` (3x3), ``t`` (3,), camera center ``C``."""
    rt = np.asarray(rt, dtype=np.float64)
    if rt.shape != (3, 4):
        raise ValueError(f"Rt must be 3x4, got {rt.shape}")
    r, t = rt[:, :3], rt[:, 3]
    center = -r.T @ t  # world position of the camera center
    return r, t, center


def _log_rotation(r: np.ndarray) -> np.ndarray:
    """Rotation matrix -> axis*angle vector (3,). Inverse of :func:`_exp_rotation`."""
    cos = float(np.clip((np.trace(r) - 1.0) / 2.0, -1.0, 1.0))
    angle = math.acos(cos)
    if angle < _EPS:
        return np.zeros(3)
    axis = np.array([r[2, 1] - r[1, 2], r[0, 2] - r[2, 0], r[1, 0] - r[0, 1]])
    return axis * (angle / (2.0 * math.sin(angle)))


def _exp_rotation(rvec: np.ndarray) -> np.ndarray:
    """Axis*angle vector (3,) -> rotation matrix via Rodrigues."""
    angle = float(np.linalg.norm(rvec))
    if angle < _EPS:
        return np.eye(3)
    k = rvec / angle
    kx = np.array([[0.0, -k[2], k[1]], [k[2], 0.0, -k[0]], [-k[1], k[0], 0.0]])
    return np.eye(3) + math.sin(angle) * kx + (1.0 - math.cos(angle)) * (kx @ kx)


def interpolate_pose(rt_src: np.ndarray, rt_dst: np.ndarray, alpha: float) -> np.ndarray:
    """Interpolate the camera pose a fraction ``alpha`` from ``rt_src`` to ``rt_dst``.

    Camera orientation is interpolated on the rotation manifold (scaled axis-angle
    of the relative rotation) and the camera CENTER is interpolated linearly, then
    recombined into a world->cam ``Rt``. ``alpha == 0`` returns ``rt_src`` exactly
    (the identity anchor) and ``alpha == 1`` returns the pose matching ``rt_dst``'s
    orientation and center. Returns a 3x4 float64 array.
    """
    r_s, _, c_s = _split_rt(rt_src)
    r_d, _, c_d = _split_rt(rt_dst)
    r_rel = r_d @ r_s.T  # world->cam rotation increment from src to dst
    r_a = _exp_rotation(alpha * _log_rotation(r_rel)) @ r_s
    c_a = (1.0 - alpha) * c_s + alpha * c_d
    t_a = -r_a @ c_a
    return np.concatenate([r_a, t_a[:, None]], axis=1)


def relative_pose_delta(rt_src: np.ndarray, rt_dst: np.ndarray) -> tuple[float, float]:
    """``(rotation_deg, baseline_m)`` between two world->cam poses.

    ``rotation_deg`` is the angle of the relative camera rotation; ``baseline_m``
    is the Euclidean distance between the two camera centers (depth-free, so it is
    the pose magnitude independent of scene content).
    """
    r_s, _, c_s = _split_rt(rt_src)
    r_d, _, c_d = _split_rt(rt_dst)
    cos = float(np.clip((np.trace(r_d @ r_s.T) - 1.0) / 2.0, -1.0, 1.0))
    return math.degrees(math.acos(cos)), float(np.linalg.norm(c_d - c_s))


def reproject(
    depth_z: np.ndarray,
    k: np.ndarray,
    rt_src: np.ndarray,
    rt_dst: np.ndarray,
    k_dst: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Reproject every source pixel into the target camera.

    Back-projects each pixel with its planar-Z ``depth_z`` to a 3D point in the
    source camera, transforms to the target camera, and projects with ``k``.
    Returns ``(u_dst, v_dst, z_dst)`` arrays shaped like ``depth_z``; pixels with
    non-finite or non-positive depth, or that land behind the target camera, get
    ``NaN`` target coords.

    ``k_dst`` projects into a target with DIFFERENT intrinsics (a cross-sensor
    pair: ScanNet++ DSLR against an undistorted iPhone frame). It defaults to
    ``k``, so every existing single-camera caller is unchanged.
    """
    depth_z = np.asarray(depth_z, dtype=np.float64)
    h, w = depth_z.shape
    k = np.asarray(k, dtype=np.float64)
    kd = k if k_dst is None else np.asarray(k_dst, dtype=np.float64)
    fx, fy, cx, cy = k[0, 0], k[1, 1], k[0, 2], k[1, 2]
    fxd, fyd, cxd, cyd = kd[0, 0], kd[1, 1], kd[0, 2], kd[1, 2]
    r_s, t_s, _ = _split_rt(rt_src)
    r_d, t_d, _ = _split_rt(rt_dst)

    yy, xx = np.mgrid[0:h, 0:w].astype(np.float64)
    valid = np.isfinite(depth_z) & (depth_z > _EPS)
    z = np.where(valid, depth_z, 1.0)  # placeholder for invalid, masked out below
    # Back-project to the source camera frame (OpenCV: x right, y down, z forward).
    x_cam = (xx - cx) / fx * z
    y_cam = (yy - cy) / fy * z
    pts_src = np.stack([x_cam, y_cam, z], axis=-1)  # (H, W, 3)
    # src cam -> world -> dst cam.
    world = (pts_src - t_s) @ r_s  # r_s.T applied on the right == (r_s.T @ v) per row
    cam_d = world @ r_d.T + t_d
    zd = cam_d[..., 2]
    front = valid & (zd > _EPS)
    u = np.where(front, fxd * cam_d[..., 0] / zd + cxd, np.nan)
    v = np.where(front, fyd * cam_d[..., 1] / zd + cyd, np.nan)
    zd = np.where(front, zd, np.nan)
    return u, v, zd


def _flow_field(u: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Per-pixel reprojection displacement magnitude from target coords ``(u, v)``."""
    h, w = u.shape
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float64)
    return np.hypot(u - xx, v - yy)  # NaN where u/v NaN


def median_flow_for_pose(
    depth_z: np.ndarray,
    k: np.ndarray,
    rt_src: np.ndarray,
    rt_dst: np.ndarray,
    *,
    stride: int = 1,
) -> float:
    """Median reprojection flow (px) for a pose pair, WITHOUT rendering the warp.

    Only :func:`reproject` runs, skipping the z-buffered splat that dominates
    :func:`warp_severity`'s cost. That makes it cheap enough to call in the inner
    loop of :func:`solve_alpha_for_flow`. ``stride`` subsamples the depth grid for
    a further speedup; the median is stable under subsampling, and the severity a
    pair actually *reports* is always re-measured by :func:`warp_severity` on the
    full grid, so ``stride`` trades targeting precision only, never accuracy.

    Subsampling REQUIRES rescaling the intrinsics with it. Subsampled index ``i``
    stands for original pixel ``i*stride``, so the pinhole that maps it is ``k /
    stride`` and the displacement it measures is in subsampled pixels; both are
    undone here (``k`` scaled down, the median scaled back up) and the mapping is
    exact, not an approximation. Leaving ``k`` alone instead silently back-projects
    the subsampled grid through the full-resolution pinhole, which biases the flow
    whenever the motion has a ROTATION component (under pure translation the flow is
    ``fx*baseline/z``, independent of pixel coordinate, so the error cancels and the
    bug hides).
    """
    depth_z = np.asarray(depth_z)
    k = np.asarray(k, dtype=np.float64)
    if stride > 1:
        s = float(stride)
        depth_z = depth_z[::stride, ::stride]
        k = np.array(
            [[k[0, 0] / s, 0.0, k[0, 2] / s], [0.0, k[1, 1] / s, k[1, 2] / s], [0.0, 0.0, 1.0]]
        )
    u, v, _ = reproject(depth_z, k, rt_src, rt_dst)
    flow = _flow_field(u, v)
    finite = flow[np.isfinite(flow)]
    if not finite.size:
        return 0.0
    return float(np.median(finite)) * (float(stride) if stride > 1 else 1.0)


def solve_alpha_for_flow(
    depth_z: np.ndarray,
    k: np.ndarray,
    rt_src: np.ndarray,
    rt_dst: np.ndarray,
    target_px: float,
    *,
    alpha_max: float = 1.0,
    stride: int = 4,
    rtol: float = 0.02,
    max_iter: int = 40,
) -> float | None:
    """Find the interpolation fraction whose warp has a median flow of ``target_px``.

    The severity ladder wants pairs spaced evenly in *pixels of real geometry
    change*, but flow-per-alpha depends on each frame pair's baseline and rotation,
    so a fixed alpha ladder yields a scene-dependent, lumpy flow histogram. Bisecting
    alpha against the measured flow instead makes the sampling uniform in the
    physical unit the axis is expressed in.

    Median flow is monotone increasing in ``alpha`` (the pose interpolation is a
    geodesic and the reprojection displacement grows along it), which is what makes
    the bisection sound; ``test_median_flow_monotone_in_alpha`` pins it.

    Returns the solved ``alpha``, or ``None`` when the target is **unreachable**:
    the full frame-to-frame motion (``alpha_max``) moves the pixels less than
    ``target_px``. Returning ``None`` rather than clamping to ``alpha_max`` keeps
    the caller from silently piling several targets onto one duplicate viewpoint.
    """
    if target_px <= 0.0:
        return 0.0
    hi_flow = median_flow_for_pose(depth_z, k, rt_src, rt_dst, stride=stride)
    if hi_flow < target_px:
        return None  # unreachable: even the full motion is smaller than the target

    lo, hi = 0.0, float(alpha_max)
    alpha = hi
    for _ in range(max_iter):
        alpha = 0.5 * (lo + hi)
        rt_a = interpolate_pose(rt_src, rt_dst, alpha)
        flow = median_flow_for_pose(depth_z, k, rt_src, rt_a, stride=stride)
        if abs(flow - target_px) <= rtol * target_px:
            return alpha
        if flow < target_px:
            lo = alpha
        else:
            hi = alpha
    return alpha


def forward_warp(
    rgb: np.ndarray,
    depth_z: np.ndarray,
    k: np.ndarray,
    rt_src: np.ndarray,
    rt_dst: np.ndarray,
    *,
    fill: float = 0.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Forward-warp ``rgb`` from the source camera into the target camera.

    Each source pixel is splatted to its reprojected target pixel with a z-buffer,
    so the surface closest to the target camera wins on collisions (occlusion).
    Disoccluded / out-of-frame target pixels stay at ``fill``. Returns
    ``(warped_uint8 (H,W,3), valid_mask (H,W) bool, flow_px (H,W) float)`` where
    ``flow_px`` is the per-source-pixel reprojection displacement magnitude (NaN
    where the source pixel does not project into the target).
    """
    rgb = np.asarray(rgb)
    if rgb.ndim != 3 or rgb.shape[2] != 3:
        raise ValueError(f"expected (H, W, 3) image, got {rgb.shape}")
    h, w = rgb.shape[:2]
    src = rgb.astype(np.float64).reshape(-1, 3)

    u, v, zd = reproject(depth_z, k, rt_src, rt_dst)
    flow = _flow_field(u, v)

    ui = np.rint(u).reshape(-1)
    vi = np.rint(v).reshape(-1)
    zf = zd.reshape(-1)
    ok = np.isfinite(ui) & np.isfinite(vi) & (ui >= 0) & (ui < w) & (vi >= 0) & (vi < h)
    tgt = vi[ok].astype(np.int64) * w + ui[ok].astype(np.int64)
    zok = zf[ok]
    src_ok = src[ok]

    # z-buffer: nearest source (smallest target depth) wins per target pixel.
    zbuf = np.full(h * w, np.inf)
    np.minimum.at(zbuf, tgt, zok)
    winner = zok <= zbuf[tgt] + 1e-6

    out = np.full((h * w, 3), float(fill))
    filled = np.zeros(h * w, dtype=bool)
    out[tgt[winner]] = src_ok[winner]
    filled[tgt[winner]] = True

    warped = np.clip(out, 0.0, 255.0).reshape(h, w, 3).astype(np.uint8)
    return warped, filled.reshape(h, w), flow


def warp_severity(
    rgb: np.ndarray,
    depth_z: np.ndarray,
    k: np.ndarray,
    rt_src: np.ndarray,
    rt_dst: np.ndarray,
    *,
    fill: float = 0.0,
) -> tuple[np.ndarray, dict[str, float]]:
    """Forward-warp and return the warped image plus the measured magnitude stats.

    ``stats`` carries ``median_flow_px`` (the severity knob), ``mean_flow_px``,
    ``rotation_deg``, ``baseline_m``, ``hole_frac`` (target pixels left at ``fill``),
    and ``valid_frac`` (source pixels that projected into the target).
    """
    warped, filled, flow = forward_warp(rgb, depth_z, k, rt_src, rt_dst, fill=fill)
    finite = flow[np.isfinite(flow)]
    rot_deg, baseline_m = relative_pose_delta(rt_src, rt_dst)
    stats = {
        "median_flow_px": float(np.median(finite)) if finite.size else 0.0,
        "mean_flow_px": float(np.mean(finite)) if finite.size else 0.0,
        "rotation_deg": rot_deg,
        "baseline_m": baseline_m,
        "hole_frac": float(1.0 - filled.mean()),
        "valid_frac": float(np.isfinite(flow).mean()),
    }
    return warped, stats


__all__ = [
    "forward_warp",
    "interpolate_pose",
    "median_flow_for_pose",
    "relative_pose_delta",
    "reproject",
    "solve_alpha_for_flow",
    "warp_severity",
]
