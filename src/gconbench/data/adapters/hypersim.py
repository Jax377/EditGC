"""Hypersim adapter: synthetic ground-truth geometry for estimator validation.

Hypersim (Roberts et al., ICCV 2021) is 461 photorealistic synthetic indoor
scenes from Apple, with exact per-pixel geometry. This adapter emits one
``CanonicalPair`` per ``(scene, cam, frame)`` carrying ``depth_gt`` (planar Z),
``normals_gt`` (OpenCV camera frame), and ``camera`` (intrinsics + extrinsics).
Because the GT is exact, the depth noise floor measured here is the *upper bound*
on estimator quality, complementing HoliCity's noisier real GT.

Verified facts from the on-disk files (checked, not assumed):

  - ``images/scene_cam_XX_geometry_hdf5/frame.NNNN.depth_meters.hdf5`` (key
    ``dataset``, (768,1024) float16) is Euclidean ray distance from the camera
    center in METERS, NOT planar Z, so it is converted with ``ray_to_planar_z``.
    This is the OPPOSITE convention to HoliCity.
  - ``normal_cam.hdf5`` ((768,1024,3) float16, [-1,1]) is camera-frame normals in
    Hypersim axes (x right, y up, z back); flipped to OpenCV (y, z negated).
  - ``semantic.hdf5`` (int16) uses ``-1`` for unlabeled/no-geometry pixels, which
    are masked to NaN in the depth GT.
  - float16 rasters overflow to inf on reduction, so everything is cast to
    float32 first.
  - Intrinsics are NOT on disk; the Hypersim default (fov_x = 60 deg, square
    pixels, principal point at image center) gives fx = fy = 886.81 at 1024 px.
    Recorded in provenance as a default, since a non-default scene would differ.
  - Extrinsics: ``_detail/cam_XX/camera_keyframe_orientations`` are cam->world
    rotations in asset units; positions scale by ``meters_per_asset_unit``.
    Converted to OpenCV world->cam Rt. Some cameras ship a keyframe 0 that is not
    a rotation (scaled, or det 1 but anisotropic); those frames are skipped by an
    orthonormality check, not a determinant check.

Pair kind: ``modality`` (tonemapped photo carrying its geometry GT). Output
mirrors the input. License: CC-BY-SA-3.0.
"""

from __future__ import annotations

import csv
import math
from collections.abc import Iterator
from pathlib import Path

import h5py
import numpy as np
from loguru import logger

from gconbench.data.adapters._gt_io import (
    hypersim_normals_to_opencv,
    ray_to_planar_z,
    tonemap_hdr,
    write_npy_arrayref,
    write_png_imageref,
)
from gconbench.schema import CameraIntrinsicsExtrinsics, CanonicalPair, Geometry
from gconbench.utils.hashing import stable_pair_id
from gconbench.utils.paths import data_root

SOURCE_ID = "hypersim"
SOURCE_VERSION = "v1"
LICENSE = "CC-BY-SA-3.0"  # Hypersim dataset, see DATA_LICENSES.md
_FOV_X_DEG = 60.0  # Hypersim default horizontal FoV (not on disk)
# A keyframe orientation is a rotation iff max|R^T R - I| <= this and det > 0. A det-only
# check (|det - 1| <= 1e-3) let through keyframe-0 matrices with det within 1e-3 of 1 but
# orthonormality error 0.006 to 0.039 (ai_036_002, ai_046_002, ai_045_001, ...; GT audit
# 2026-10-11): those frames were rendered by a non-rigid camera, so a warp anchored on
# them carries 17 to 22 px of flow at alpha 0, about 840 px per unit of error. Measured
# on all 523 cameras on disk (float64 keyframes, 2026-11-14): every keyframe other than 0
# is exact (below 1e-15). Keyframe 0 is exact on 60 cameras, carries float32-level error
# on 421 (at most 3.6e-6, i.e. ~0.003 px at alpha 0) and a real defect on 42: 40 above
# 1e-3 and two mild ones, 8.6e-5 (ai_043_005 cam_00) and 6.0e-4 (ai_034_003 cam_01).
# 1e-5 passes the float32 level and rejects every defect; 1e-3 would admit up to ~0.8 px
# of fake identity flow, more than the ladder's 0.5 px rung. The training loader
# (scripts/training/hypersim_pairs.py corrupt_keyframes) keeps its own 1e-3.
_ORTHO_TOL = 1e-5


def _h5(path: Path) -> np.ndarray:
    with h5py.File(path, "r") as f:
        return f["dataset"][:]


def _meters_per_asset_unit(scene_dir: Path) -> float:
    csv_path = scene_dir / "_detail" / "metadata_scene.csv"
    with open(csv_path, encoding="utf-8") as f:
        for row in csv.reader(f):
            if row and row[0] == "meters_per_asset_unit":
                return float(row[1])
    raise ValueError(f"meters_per_asset_unit not found in {csv_path}")


def _intrinsics(width: int, height: int) -> tuple[float, float, float, float]:
    fx = (width / 2.0) / math.tan(math.radians(_FOV_X_DEG) / 2.0)
    return fx, fx, (width - 1) / 2.0, (height - 1) / 2.0  # fx, fy, cx, cy


def _world_to_cam_opencv(
    r_cam2world: np.ndarray, position_assets: np.ndarray, mpu: float
) -> list[list[float]]:
    """Hypersim cam->world keyframe pose to an OpenCV world->cam 3x4 Rt.

    ``r_cam2world`` maps camera-frame vectors (OpenGL-like: x right, y up, z
    back) to world. The OpenCV camera frame negates y and z. ``position`` is the
    camera center in asset units, scaled to meters by ``mpu``.
    """
    r = np.asarray(r_cam2world, dtype=np.float64)
    ortho_err = float(np.abs(r.T @ r - np.eye(3)).max())
    det = float(np.linalg.det(r))
    if ortho_err > _ORTHO_TOL or det <= 0.0:
        raise ValueError(
            f"orientation is not a proper rotation (max|R^T R - I|={ortho_err:.4f}, det={det:.4f})"
        )
    center = np.asarray(position_assets, dtype=np.float64) * mpu
    r_w2c = r.T
    t = -r_w2c @ center
    flip = np.diag([1.0, -1.0, -1.0])
    r_cv = flip @ r_w2c
    t_cv = flip @ t
    rt = np.concatenate([r_cv, t_cv[:, None]], axis=1)  # (3, 4)
    return [[float(v) for v in row] for row in rt]


class HypersimAdapter:
    """Emit GT-bearing ``CanonicalPair`` rows from on-disk Hypersim frames."""

    source_id = SOURCE_ID
    source_version = SOURCE_VERSION
    license = LICENSE

    def __init__(self, root: Path) -> None:
        self.root = Path(root)
        self._rel_prefix = self.root.resolve().relative_to(data_root()).as_posix()

    def _rel(self, *parts: str) -> str:
        return "/".join([self._rel_prefix, *parts])

    def pairs(self) -> Iterator[CanonicalPair]:
        for scene_dir in sorted(p for p in self.root.glob("ai_*_*") if p.is_dir()):
            try:
                mpu = _meters_per_asset_unit(scene_dir)
            except (OSError, ValueError):
                continue  # incomplete scene download; skip rather than guess
            scene = scene_dir.name
            for geom_dir in sorted(scene_dir.glob("images/scene_cam_*_geometry_hdf5")):
                cam = geom_dir.name.replace("_geometry_hdf5", "").replace(
                    "scene_", ""
                )  # e.g. cam_00
                final_dir = scene_dir / "images" / f"scene_{cam}_final_hdf5"
                detail = scene_dir / "_detail" / cam
                orient_path = detail / "camera_keyframe_orientations.hdf5"
                pos_path = detail / "camera_keyframe_positions.hdf5"
                if not (final_dir.is_dir() and orient_path.is_file() and pos_path.is_file()):
                    continue
                orientations = _h5(orient_path)  # (Nframes, 3, 3)
                positions = _h5(pos_path)  # (Nframes, 3)

                for depth_path in sorted(geom_dir.glob("frame.*.depth_meters.hdf5")):
                    frame = depth_path.name.split(".")[1]  # "0000"
                    frame_idx = int(frame)
                    color_path = final_dir / f"frame.{frame}.color.hdf5"
                    if not color_path.is_file() or frame_idx >= len(orientations):
                        continue
                    try:
                        yield self._build_pair(
                            scene,
                            cam,
                            frame,
                            frame_idx,
                            geom_dir,
                            color_path,
                            depth_path,
                            orientations[frame_idx],
                            positions[frame_idx],
                            mpu,
                        )
                    except ValueError as exc:
                        # A few upstream Hypersim keyframes have a non-rotation
                        # orientation (e.g. ai_011_003 cam_01 frame 0, det=16.78, or
                        # ai_036_002 cam_00 frame 0, det 1.0003 but max|R^T R - I|
                        # 0.021); skip the bad frame so it does not abort the scene.
                        logger.warning(f"hypersim: skipping {scene}/{cam}/frame.{frame}: {exc}")
                        continue

    def _build_pair(
        self,
        scene,
        cam,
        frame,
        frame_idx,
        geom_dir,
        color_path,
        depth_path,
        orientation,
        position,
        mpu,
    ) -> CanonicalPair:
        canon = ("canonical", scene, cam, f"frame.{frame}")

        # Input: tonemapped HDR color -> sRGB PNG.
        color = _h5(color_path).astype(np.float32)
        input_ref = write_png_imageref(tonemap_hdr(color), self._rel(*canon, "input.png"))

        # Depth GT: ray distance -> planar Z (meters), sky/unlabeled -> NaN.
        depth = _h5(depth_path).astype(np.float32)
        height, width = int(depth.shape[0]), int(depth.shape[1])
        fx, fy, cx, cy = _intrinsics(width, height)
        depth_z = ray_to_planar_z(depth, fx, fy, cx, cy)
        sem_path = geom_dir / f"frame.{frame}.semantic.hdf5"
        region_rel = None
        if sem_path.is_file():
            sem = _h5(sem_path).astype(np.int16)
            depth_z = np.where(sem == -1, np.float32(np.nan), depth_z).astype(np.float32)
            # Materialize the semantic map for the per-region error breakdown
            # (where does the estimator err most: which class). Metric metadata,
            # not geometry GT, so it rides provenance, not the schema.
            region_rel = self._rel(*canon, "semantic.npy")
            write_npy_arrayref(sem, region_rel, unit="class_id")
        depth_ref = write_npy_arrayref(depth_z, self._rel(*canon, "depth_gt.npy"), unit="meters")

        # Normals GT (optional): camera frame -> OpenCV.
        normals_ref = None
        normal_path = geom_dir / f"frame.{frame}.normal_cam.hdf5"
        if normal_path.is_file():
            normals = hypersim_normals_to_opencv(_h5(normal_path).astype(np.float32))
            normals_ref = write_npy_arrayref(
                normals, self._rel(*canon, "normals_gt.npy"), unit="unit_vector"
            )

        camera = CameraIntrinsicsExtrinsics(
            K=[[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]],
            Rt=_world_to_cam_opencv(orientation, position, mpu),
            image_height=height,
            image_width=width,
        )
        geometry = Geometry(depth_gt=depth_ref, normals_gt=normals_ref, camera=camera)
        provenance = {
            "role": "gt_validation",
            "gt_field": "depth_gt",
            # Fixed-geometry scene unit: each (scene, cam, frame) is a distinct
            # camera pose (the camera moves through the building), so the frame is
            # the scene, NOT the ai_XXX scene folder kept in "scene" below.
            "scene_key": f"{SOURCE_ID}/{scene}/{cam}/frame.{frame}",
            "scene": scene,
            "cam": cam,
            "frame": str(frame_idx),
            "intrinsics_source": "hypersim_default_fov60",
            "camera_convention": "opengl_to_opencv",
            # Hypersim asset world frame is +Z up (gravity = -Z), confirmed from
            # the data and the upstream README; consumed by geocalib_gravity_vs_gt.
            "world_up": "0,0,1",
            "normals_available": str(normals_ref is not None),
        }
        if region_rel is not None:
            provenance["region_map_path"] = region_rel
            provenance["region_map_kind"] = "hypersim_semantic"
        return CanonicalPair(
            pair_id=stable_pair_id(SOURCE_ID, scene, cam, frame),
            source_id=SOURCE_ID,
            source_version=SOURCE_VERSION,
            pair_kind="modality",
            input=input_ref,
            output=input_ref,
            geometry=geometry,
            license=LICENSE,
            provenance=provenance,
        )
