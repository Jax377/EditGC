"""Hypersim intrinsic-recombination adapter: same-domain geometry-PRESERVED positives.

Hypersim's intrinsic decomposition ``color = diffuse_reflectance *
diffuse_illumination + residual`` is exact (mean abs err ~0.0008), so recombining
the layers gives a photorealistic image with a DIFFERENT appearance but BYTE-FOR-
BYTE identical geometry. Two positive controls per frame:

  - photo -> albedo: output is the diffuse reflectance (shading removed),
  - photo -> relight: output recombines a per-channel-scaled illumination
    (a warm/cool light change) with the original reflectance and residual.

Both are ``role == "positive_control"`` (geometry preserved, appearance changed):
a geometry-consistency metric MUST stay at its noise floor, only appearance should
move. Because they are Hypersim renders, they are the SAME-domain positives that
pair with the ``hypersim_warp`` real negatives in one separation report (no
domain confound). Each pair also carries the GT geometry block (depth / normals /
camera), so it doubles as an estimator-vs-GT row.

Pair kind: ``synth_synth``. License inherits Hypersim's. The HDR layers are
tonemapped before writing and float16 is cast to float32 (overflow guard).
"""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import numpy as np
from loguru import logger

from gconbench.data.adapters._gt_io import (
    hypersim_normals_to_opencv,
    ray_to_planar_z,
    tonemap_hdr,
    write_npy_arrayref,
    write_png_imageref,
)
from gconbench.data.adapters.hypersim import (
    LICENSE as HYPERSIM_LICENSE,
)
from gconbench.data.adapters.hypersim import (
    _h5,
    _intrinsics,
    _meters_per_asset_unit,
    _world_to_cam_opencv,
)
from gconbench.schema import CameraIntrinsicsExtrinsics, CanonicalPair, Geometry
from gconbench.utils.hashing import stable_pair_id
from gconbench.utils.paths import data_root

SOURCE_ID = "hypersim_recomb"
SOURCE_VERSION = "v1"
LICENSE = HYPERSIM_LICENSE
# Per-channel illumination gain for the relight positive (a warm light shift).
_RELIGHT_GAIN = np.array([1.4, 1.0, 0.65], dtype=np.float32)
# The recombinations by name, in the order the rows are emitted. One definition: the
# ``content`` option of ``hypersim_warp`` (the joint ladder) moves
# exactly these images through a camera step.
RECIPES: tuple[str, ...] = ("albedo", "relight")


def recombined(recipe: str, refl: np.ndarray, illum: np.ndarray, resid: np.ndarray) -> np.ndarray:
    """The linear HDR image of one recombination of a frame's intrinsic layers.

    The layers are used as read (float32, not cleaned of NaN): the tonemapper is the
    only step between this and the stored PNG.
    """
    if recipe == "albedo":
        return refl  # shading removed
    if recipe == "relight":
        return refl * (illum * _RELIGHT_GAIN) + resid  # warm light shift, same geometry
    raise ValueError(f"unknown recombination {recipe!r}; known: {RECIPES}")


class HypersimRecombAdapter:
    """Emit intrinsic-recombination ``synth_synth`` positive controls with GT."""

    source_id = SOURCE_ID
    source_version = SOURCE_VERSION
    license = LICENSE

    def __init__(
        self, root: Path, *, frame_stride: int = 20, max_cams_per_scene: int | None = None
    ) -> None:
        self.root = Path(root)
        self._rel_prefix = self.root.resolve().relative_to(data_root()).as_posix()
        self._stride = max(1, frame_stride)
        # Mirrors HypersimWarpAdapter's cap. These positives are the SAME-DOMAIN
        # appearance floor the negatives' geometry sensitivity is measured against
        # (see eval/failure_analysis.mdgc), so they have to cover the same scenes and
        # cameras: a floor read off different rooms is a different floor.
        self._max_cams = max_cams_per_scene

    def _rel(self, *parts: str) -> str:
        return "/".join([self._rel_prefix, *parts])

    def pairs(self) -> Iterator[CanonicalPair]:
        for scene_dir in sorted(p for p in self.root.glob("ai_*_*") if p.is_dir()):
            try:
                mpu = _meters_per_asset_unit(scene_dir)
            except (OSError, ValueError):
                continue
            scene = scene_dir.name
            used = 0
            for geom_dir in sorted(scene_dir.glob("images/scene_cam_*_geometry_hdf5")):
                if self._max_cams is not None and used >= self._max_cams:
                    break
                cam = geom_dir.name.replace("_geometry_hdf5", "").replace("scene_", "")
                final_dir = scene_dir / "images" / f"scene_{cam}_final_hdf5"
                detail = scene_dir / "_detail" / cam
                orient_path = detail / "camera_keyframe_orientations.hdf5"
                pos_path = detail / "camera_keyframe_positions.hdf5"
                if not (final_dir.is_dir() and orient_path.is_file() and pos_path.is_file()):
                    continue
                used += 1
                orientations = _h5(orient_path)
                positions = _h5(pos_path)
                depth_paths = sorted(geom_dir.glob("frame.*.depth_meters.hdf5"))
                for f_i in range(0, len(depth_paths), self._stride):
                    if f_i >= len(orientations):
                        continue
                    try:
                        yield from self._frame_pairs(
                            scene,
                            cam,
                            geom_dir,
                            final_dir,
                            depth_paths[f_i],
                            f_i,
                            orientations[f_i],
                            positions[f_i],
                            mpu,
                        )
                    except (ValueError, OSError) as exc:
                        logger.warning(
                            f"hypersim_recomb: skipping {scene}/{cam}/frame {f_i}: {exc}"
                        )
                        continue

    def _frame_pairs(
        self, scene, cam, geom_dir, final_dir, depth_path, f_i, orientation, position, mpu
    ) -> Iterator[CanonicalPair]:
        frame = depth_path.name.split(".")[1]
        fdir = final_dir
        color_path = fdir / f"frame.{frame}.color.hdf5"
        refl_path = fdir / f"frame.{frame}.diffuse_reflectance.hdf5"
        illum_path = fdir / f"frame.{frame}.diffuse_illumination.hdf5"
        resid_path = fdir / f"frame.{frame}.residual.hdf5"
        if not all(p.is_file() for p in (color_path, refl_path, illum_path, resid_path)):
            return

        color = _h5(color_path).astype(np.float32)
        refl = _h5(refl_path).astype(np.float32)
        illum = _h5(illum_path).astype(np.float32)
        resid = _h5(resid_path).astype(np.float32)
        height, width = int(color.shape[0]), int(color.shape[1])

        canon = ("canonical", scene, cam, f"frame.{frame}")
        input_ref = write_png_imageref(tonemap_hdr(color), self._rel(*canon, "input.png"))
        geometry = self._geometry(geom_dir, frame, width, height, orientation, position, mpu, canon)

        outputs = {recipe: recombined(recipe, refl, illum, resid) for recipe in RECIPES}
        for recipe, arr in outputs.items():
            out_ref = write_png_imageref(
                tonemap_hdr(arr), self._rel(*canon, f"recomb_{recipe}.png")
            )
            yield CanonicalPair(
                pair_id=stable_pair_id(SOURCE_ID, scene, cam, frame, recipe),
                source_id=SOURCE_ID,
                source_version=SOURCE_VERSION,
                pair_kind="synth_synth",
                input=input_ref,
                output=out_ref,
                geometry=geometry,
                license=LICENSE,
                provenance={
                    "role": "positive_control",
                    "control_polarity": "positive",
                    "expected_band": "consistent",
                    "recipe": f"intrinsic_{recipe}",
                    "scene_key": f"{SOURCE_ID}/{scene}/{cam}/frame.{frame}",
                    "scene": scene,
                    "cam": cam,
                    "frame": str(f_i),
                    "intrinsics_source": "hypersim_default_fov60",
                    "world_up": "0,0,1",
                },
            )

    def _geometry(self, geom_dir, frame, width, height, orientation, position, mpu, canon):
        fx, fy, cx, cy = _intrinsics(width, height)
        depth = _h5(geom_dir / f"frame.{frame}.depth_meters.hdf5").astype(np.float32)
        depth_z = ray_to_planar_z(depth, fx, fy, cx, cy)
        sem_path = geom_dir / f"frame.{frame}.semantic.hdf5"
        if sem_path.is_file():
            sem = _h5(sem_path).astype(np.int16)
            depth_z = np.where(sem == -1, np.float32(np.nan), depth_z).astype(np.float32)
        depth_ref = write_npy_arrayref(depth_z, self._rel(*canon, "depth_gt.npy"), unit="meters")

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
        return Geometry(depth_gt=depth_ref, normals_gt=normals_ref, camera=camera)
