"""ScanNet++ geometry: camera loading and laser-scan depth rendering.

Keep the camera model and pixel-centre convention consistent with the rendered depth.

**Intrinsics come from `nerfstudio/transforms_undistorted.json`, never from
`colmap/cameras.txt`.** The COLMAP model describes the FISHEYE originals
(`OPENCV_FISHEYE`, fl ~617 on scene 00777c41d4); the undistorted images we score
are PINHOLE with fl ~464 at the same 1752x1168. Reading the COLMAP intrinsics
against undistorted pixels is a 33% focal error that still produces a plausible
looking flow field.

**Extrinsics come from `colmap/images.txt`.** Those are world-to-camera in OpenCV
axes, which is exactly what `renderers/gtwarp.py` consumes, so no conversion is
needed. The nerfstudio file carries the same poses as camera-to-world in
OpenGL/Blender axes; using it would require a y/z flip and an inverse, i.e. two
chances to be silently wrong. Undistortion does not move the camera, so the
COLMAP extrinsics are valid for the undistorted images.

Depth is rendered by ray casting the decimated laser-scan mesh
(`mesh_aligned_0.05.ply`) with Open3D's embree backend. RoMa's toolkit renders
with `renderpy` (OpenGL, Linux); that is not needed. The rays are built with
camera-space direction z == 1, so the returned ray parameter IS planar Z in
metres, which is the convention `gtwarp` expects (and the opposite of Hypersim's
ray distance). `tests/unit/test_scannetpp_geometry.py` pins that against a
synthetic plane rather than trusting the backend's parameterisation.

**Pixel centres (fixed 2026-11-15).** The repo puts pixel i's centre at i + 0.5
(`camera_rays`, covis_strata, the SIFT screen), so a principal point at the image centre is
cx = W/2. The undistorted intrinsics come from ScanNet++'s toolkit, whose cv2 undistortion
puts pixel centres at INTEGERS: its cx = W/2 is pixel W/2's centre, half a pixel right of the
image centre. `load_scene` therefore returns K with (cx, cy) + PRINCIPAL_POINT_SHIFT (0.5).
Measured before the fix (scripts/scannetpp_convention_check.py sweep, 758 well-matched exam
and test-tier pairs, SIFT inliers against the exact per-keypoint label): the end-point median
fell by 0.0041 px [0.0027, 0.0058] at + 0.5 (0.034 px on the 320 px rung), K - 0.5 was
significantly worse, and the best shift lay between + 0.25 and + 0.75. Ladders, screens and
scorer caches built before 2026-11-15 used the file's K as read (the old convention).

Pixels where the mesh has no geometry (windows, mirrors, unscanned surfaces) come
back as NaN. They are holes and must be excluded, not treated as background: the
Hypersim ladder's `hole_frac` trap was exactly this conflation.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path, PurePosixPath

import numpy as np

MESH_REL = "scans/mesh_aligned_0.05.ply"
COLMAP_REL = "dslr/colmap/images.txt"
TRANSFORMS_REL = "dslr/nerfstudio/transforms_undistorted.json"
IMAGES_REL = "dslr/resized_undistorted_images"
MASKS_REL = "dslr/resized_undistorted_masks"
ANON_RGB = (255, 0, 255)  # anonymised regions are painted magenta
# The toolkit's undistortion puts pixel centres at integers; the repo at i + 0.5.
PRINCIPAL_POINT_SHIFT = 0.5


@dataclass(frozen=True)
class Frame:
    """One undistorted DSLR frame with its world-to-camera pose (OpenCV)."""

    name: str
    t_wc: np.ndarray  # (4, 4) world -> camera, OpenCV axes
    is_bad: bool
    image: Path
    mask: Path | None


@dataclass(frozen=True)
class Scene:
    scene_id: str
    root: Path
    k: np.ndarray  # (3, 3) pinhole intrinsics of the undistorted images
    width: int
    height: int
    frames: tuple[Frame, ...]

    @property
    def good_frames(self) -> tuple[Frame, ...]:
        return tuple(f for f in self.frames if not f.is_bad)


def quat_to_rotation(qw: float, qx: float, qy: float, qz: float) -> np.ndarray:
    """COLMAP stores rotation as a Hamilton quaternion, world -> camera."""
    n = np.sqrt(qw * qw + qx * qx + qy * qy + qz * qz)
    qw, qx, qy, qz = qw / n, qx / n, qy / n, qz / n
    return np.array(
        [
            [1 - 2 * (qy * qy + qz * qz), 2 * (qx * qy - qz * qw), 2 * (qx * qz + qy * qw)],
            [2 * (qx * qy + qz * qw), 1 - 2 * (qx * qx + qz * qz), 2 * (qy * qz - qx * qw)],
            [2 * (qx * qz - qy * qw), 2 * (qy * qz + qx * qw), 1 - 2 * (qx * qx + qy * qy)],
        ],
        dtype=np.float64,
    )


def read_colmap_poses(path: Path) -> dict[str, np.ndarray]:
    """image BASENAME -> (4, 4) world-to-camera. COLMAP writes two lines per
    image; the second holds 2D observations and is skipped.

    That second line is EMPTY in ScanNet++'s iPhone models, which are registered
    with zero observations per image ("mean observations per image: 0.0"), while
    the DSLR models carry thousands of points on it. Dropping blank lines before
    pairing therefore reads the iPhone files at HALF rate (919 registered frames
    -> 460 loaded, every second one silently gone) and leaves the DSLR files
    correct, so the loss looks like sparse registration rather than a parser bug.
    Blank lines are kept here and only comments are dropped, so the strict
    two-lines-per-image pairing holds for both.

    Keys are normalised to the basename because ScanNet++ is not consistent about
    them: scene 00777c41d4's iPhone model names images ``frame_000000.jpg`` while
    00dd871005's names them ``iphone/frame_000000.jpg``. Matching on the raw
    string silently drops every frame of the prefixed scenes, which looks like
    missing data rather than a bug.
    """
    poses: dict[str, np.ndarray] = {}
    with path.open(encoding="utf-8") as fh:
        lines = [ln.strip() for ln in fh if not ln.startswith("#")]
    for line in lines[::2]:
        parts = line.split()
        if len(parts) < 10:
            continue
        qw, qx, qy, qz, tx, ty, tz = (float(v) for v in parts[1:8])
        t = np.eye(4, dtype=np.float64)
        t[:3, :3] = quat_to_rotation(qw, qx, qy, qz)
        t[:3, 3] = (tx, ty, tz)
        key = PurePosixPath(parts[9].replace("\\", "/")).name
        if key in poses:
            raise ValueError(f"{path}: duplicate image basename {key!r}; cannot normalise keys")
        poses[key] = t
    return poses


def load_scene(scene_dir: str | Path) -> Scene:
    root = Path(scene_dir)
    meta = json.loads((root / TRANSFORMS_REL).read_text(encoding="utf-8"))
    if meta.get("camera_model") != "PINHOLE":
        raise ValueError(f"{root.name}: expected PINHOLE undistorted intrinsics, got {meta!r}")
    # the file's principal point is in the toolkit's integer-centre convention; + 0.5 puts
    # it in the repo's (pixel i centred at i + 0.5), see the module docstring
    k = np.array(
        [
            [meta["fl_x"], 0.0, meta["cx"] + PRINCIPAL_POINT_SHIFT],
            [0.0, meta["fl_y"], meta["cy"] + PRINCIPAL_POINT_SHIFT],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    poses = read_colmap_poses(root / COLMAP_REL)
    img_dir, mask_dir = root / IMAGES_REL, root / MASKS_REL

    frames = []
    for entry in list(meta.get("frames", [])) + list(meta.get("test_frames", [])):
        name = Path(entry["file_path"]).name
        if name not in poses:
            continue
        img = img_dir / name
        if not img.is_file():
            continue
        mask = mask_dir / (Path(name).stem + ".png")
        frames.append(
            Frame(
                name=name,
                t_wc=poses[name],
                is_bad=bool(entry.get("is_bad", False)),
                image=img,
                mask=mask if mask.is_file() else None,
            )
        )
    if not frames:
        raise ValueError(f"{root.name}: no frames with both a pose and an image")
    return Scene(
        scene_id=root.name,
        root=root,
        k=k,
        width=int(meta["w"]),
        height=int(meta["h"]),
        frames=tuple(sorted(frames, key=lambda f: f.name)),
    )


@lru_cache(maxsize=4)
def _scene_geometry(mesh_path: str):
    """Embree BVH for one mesh. Cached: building it dominates a per-frame render."""
    import open3d as o3d

    mesh = o3d.io.read_triangle_mesh(mesh_path)
    if not mesh.has_triangles():
        raise ValueError(f"{mesh_path}: mesh has no triangles")
    scene = o3d.t.geometry.RaycastingScene()
    scene.add_triangles(o3d.t.geometry.TriangleMesh.from_legacy(mesh))
    return scene


def camera_rays(k: np.ndarray, t_wc: np.ndarray, width: int, height: int) -> np.ndarray:
    """(H, W, 6) rays whose camera-space direction has z == 1.

    That normalisation is the whole trick: the ray parameter returned by the
    caster is then planar Z in metres, so no ray-distance conversion is needed
    and there is nothing to get wrong between here and ``gtwarp``.
    """
    u, v = np.meshgrid(np.arange(width) + 0.5, np.arange(height) + 0.5)
    fx, fy, cx, cy = k[0, 0], k[1, 1], k[0, 2], k[1, 2]
    d_cam = np.stack([(u - cx) / fx, (v - cy) / fy, np.ones_like(u)], axis=-1)
    r_wc, t = t_wc[:3, :3], t_wc[:3, 3]
    centre = -r_wc.T @ t
    d_world = d_cam @ r_wc  # == (R^T d)^T per pixel
    rays = np.empty((height, width, 6), dtype=np.float32)
    rays[..., :3] = centre.astype(np.float32)
    rays[..., 3:] = d_world.astype(np.float32)
    return rays


def render_depth(
    mesh_path: str | Path, k: np.ndarray, t_wc: np.ndarray, width: int, height: int
) -> np.ndarray:
    """Planar-Z depth in metres, NaN where the mesh has no surface."""
    import open3d as o3d

    scene = _scene_geometry(str(mesh_path))
    rays = camera_rays(k, t_wc, width, height)
    hit = scene.cast_rays(o3d.core.Tensor(rays))["t_hit"].numpy()
    depth = np.where(np.isfinite(hit) & (hit > 0), hit, np.nan).astype(np.float32)
    return depth


def cached_depth_grid(
    k: np.ndarray, width: int, height: int, depth_width: int
) -> tuple[np.ndarray, int, int]:
    """Intrinsics and size of a depth cache rendered ``depth_width`` px wide.

    Returns ``(k_scaled, w, h)`` with ``w = depth_width``, ``h = round(height * w /
    width)`` and K scaled PER AXIS by the grid actually used (``w/width``,
    ``h/height``). Rounding the height makes the vertical factor differ from the
    horizontal one, and the training loaders resize the image to exactly this grid,
    so an isotropic K is registered against a different image than the depth
    (0.5 px at the bottom of the DSLR grid). Scaling by the principal point
    instead of the width, as the cross-sensor prep once did for the iPhone, put the
    560-px grid on a 1917-px virtual image: up to 6.4 px of depth-to-image
    misregistration at the far corner of the training grid (audit 2026-10-11).
    """
    w = int(depth_width)
    h = round(height * depth_width / width)
    ks = np.asarray(k, dtype=np.float64).copy()
    ks[0] *= w / width
    ks[1] *= h / height
    return ks, w, h


def undistort_source_mask(k: np.ndarray, dist: np.ndarray, width: int, height: int) -> np.ndarray:
    """True where ``cv2.undistort(image, k, dist)`` has a source pixel.

    Undistorting with the original K (no new camera matrix) leaves the corners of a
    barrel-distorted frame without a source; they come out black. The mesh depth
    rendered with the same pinhole is valid there, so without this mask those
    pixels are labelled matchable (2.4 % of the iPhone frame on ScanNet++, audit
    2026-10-11). Derived from the same OpenCV call on a constant image, so it
    follows exactly the resampling the frames went through.
    """
    import cv2

    ones = np.full((int(height), int(width)), 255, dtype=np.uint8)
    und = cv2.undistort(ones, np.asarray(k, dtype=np.float64), np.asarray(dist, dtype=np.float64))
    return und > 127


def anon_valid_mask(mask_path: Path | None, height: int, width: int) -> np.ndarray:
    """True where the pixel is usable. ScanNet++ masks are 255 = valid, 0 = anonymised."""
    if mask_path is None or not Path(mask_path).is_file():
        return np.ones((height, width), dtype=bool)
    from PIL import Image

    m = np.asarray(Image.open(mask_path).convert("L"))
    if m.shape != (height, width):
        m = np.asarray(Image.open(mask_path).convert("L").resize((width, height), Image.NEAREST))
    return m > 127
