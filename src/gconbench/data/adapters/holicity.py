"""HoliCity adapter: real-world ground-truth geometry for estimator validation.

HoliCity (Zhou et al. 2020) is street-level London imagery registered to a CAD
city model, exposed as 512x512 perspective crops with per-modality ground truth:
RGB image, planar-Z depth, surface normals, camera, vanishing points, planes,
segmentation. It is the richest *real* GT source in this benchmark, so it
anchors the estimator-vs-GT noise floor (how much of a geometry-consistency
score is the estimator's own error rather than a real edit).

This adapter emits one ``CanonicalPair`` per crop that has BOTH a depth file and
a camera file, with ``geometry.depth_gt`` (planar Z, sky -> NaN) and
``geometry.camera`` populated. Verified facts from the on-disk files (do not
assume, they were checked):

  - Depth is planar Z in meters (npz key ``depth``, shape (512, 512, 1)); value
    0 is a sky/invalid sentinel (~50% of pixels), NOT 0 m. It is the OPPOSITE
    convention to Hypersim (ray distance), so NO ray->Z conversion is applied.
  - Depth and normal modalities exist only under the ``2019-04`` capture folder
    and are not co-extensive, so coverage is sparse and per-crop joins must be
    checked, never assumed.
  - Camera npz has a 4x4 world->cam ``R`` and an integer ``fov`` (90 for all
    crops); intrinsics are not on disk and are derived from fov + 512px.

  - Normals (npz key ``normal``, (512,512,3) unit vectors) are stored in the
    OpenGL camera frame (x right, y up, z back); flipped to OpenCV (negate y, z),
    the same frame as the Hypersim GT and Metric3D output. Convention verified
    to 0.08 deg median angular error against depth-derived normals. Coverage is
    sparse (only crops with a normal file get ``normals_gt``).

Camera extrinsics (``camera.Rt``) are the HoliCity world->cam R flipped from its
OpenGL camera frame to OpenCV (negate y,z), consistent with the OpenCV depth and
normals. The world-up axis is +Z, recorded as ``provenance["world_up"]="0,0,1"``;
verified by GeoCalib gravity matching this Rt to 0.5 deg (roll) / 0.7 deg (pitch)
median over 40 crops, which enables ``geocalib_gravity_vs_gt`` on HoliCity.

Layout note: ``image-v1``, ``depth-v1``, ``normal-v1`` are double-nested
(``image-v1/image-v1/<date>/``); ``camr-v1`` goes straight to ``<date>/``.
The join key is the full crop id ``<pano>_LD_<yaw>_<pitch>``.

Pair kind: ``modality`` (photo carrying its geometry GT). The output mirrors the
input for now; a colorized depth render as the output is left to the viewer
slice. License: HoliCity is non-commercial research; raw imagery is Google
Street View, so redistribution of derived crops is constrained.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Iterator
from pathlib import Path

import numpy as np

from gconbench.data.adapters._gt_io import (
    imageref_for_existing,
    opengl_cam_normals_to_opencv,
    write_npy_arrayref,
)
from gconbench.schema import (
    CameraIntrinsicsExtrinsics,
    CanonicalPair,
    Geometry,
)
from gconbench.utils.hashing import stable_pair_id
from gconbench.utils.paths import data_root

SOURCE_ID = "holicity"
SOURCE_VERSION = "v1"
LICENSE = "Non-commercial research"  # label from DATA_LICENSES.md


def _derive_camera(camr_path: Path, height: int, width: int) -> CameraIntrinsicsExtrinsics:
    """Build pinhole intrinsics+extrinsics from a HoliCity ``*_camr.npz``.

    ``R`` is a 4x4 world->cam matrix in HoliCity's OpenGL camera frame (x right,
    y up, z back), matching the stored normals. It is flipped to OpenCV (negate
    the y,z camera axes: ``F @ R[:3,:3]`` and ``F @ R[:3,3]``, ``F=diag(1,-1,-1)``)
    so the extrinsics are consistent with the OpenCV depth, normals, and K. With
    the world-up axis +Z, GeoCalib-predicted gravity matches this Rt to 0.5 deg
    (roll) / 0.7 deg (pitch) median over 40 crops. Intrinsics from the stored
    ``fov`` and crop size: ``fx = fy = (W/2)/tan(fov/2)``, principal point centered.
    """
    cam = np.load(camr_path)
    r = np.asarray(cam["R"], dtype=float)
    fov_deg = float(cam["fov"])
    f = (width / 2.0) / math.tan(math.radians(fov_deg) / 2.0)
    cx, cy = width / 2.0, height / 2.0
    k = [[f, 0.0, cx], [0.0, f, cy], [0.0, 0.0, 1.0]]
    flip = np.diag([1.0, -1.0, -1.0])
    r_cv = flip @ r[:3, :3]
    t_cv = flip @ r[:3, 3]
    rt = [[*r_cv[i].tolist(), float(t_cv[i])] for i in range(3)]
    return CameraIntrinsicsExtrinsics(K=k, Rt=rt, image_height=int(height), image_width=int(width))


class HoliCityAdapter:
    """Emit GT-bearing ``CanonicalPair`` rows from on-disk HoliCity crops."""

    source_id = SOURCE_ID
    source_version = SOURCE_VERSION
    license = LICENSE

    def __init__(self, root: Path, crop_ids: Iterable[str] | None = None) -> None:
        self.root = Path(root)
        # Optional fixed selection (e.g. the shared split's fresh test crops). Every
        # requested crop must resolve, otherwise pairs() raises at the end.
        self.crop_ids = None if crop_ids is None else frozenset(crop_ids)
        # Pair paths are data-root-relative; derive the prefix once.
        self._rel_prefix = self.root.resolve().relative_to(data_root()).as_posix()

    def _rel(self, *parts: str) -> str:
        return "/".join([self._rel_prefix, *parts])

    def pairs(self) -> Iterator[CanonicalPair]:
        depth_root = self.root / "perspective" / "depth-v1" / "depth-v1"
        emitted: set[str] = set()
        if depth_root.is_dir():
            yield from self._pairs(depth_root, emitted)
        if self.crop_ids is not None and emitted != self.crop_ids:
            missing = sorted(self.crop_ids - emitted)
            raise ValueError(
                f"{len(missing)} requested HoliCity crop(s) did not resolve to a fully "
                f"joinable crop (depth + image + camr): {missing[:10]}"
            )

    def _pairs(self, depth_root: Path, emitted: set[str]) -> Iterator[CanonicalPair]:
        for depth_path in sorted(depth_root.glob("*/*_dpth.npz")):
            date = depth_path.parent.name
            crop_id = depth_path.stem.rsplit("_", 1)[0]  # drop the _dpth suffix
            if self.crop_ids is not None and crop_id not in self.crop_ids:
                continue

            image_path = (
                self.root / "perspective" / "image-v1" / "image-v1" / date / f"{crop_id}_imag.jpg"
            )
            camr_path = self.root / "perspective" / "camr-v1" / date / f"{crop_id}_camr.npz"
            if not image_path.is_file() or not camr_path.is_file():
                # Coverage is non-uniform; emit only fully-joinable crops so the
                # manifest never points an ArrayRef at a missing file.
                continue
            normal_path = (
                self.root / "perspective" / "normal-v1" / "normal-v1" / date / f"{crop_id}_nrml.npz"
            )

            depth = np.squeeze(np.load(depth_path)["depth"].astype(np.float32))
            height, width = int(depth.shape[0]), int(depth.shape[1])
            # 0 is sky/invalid, not 0 m: mask to NaN so vs-GT metrics drop it.
            depth = np.where(depth > 0.0, depth, np.float32(np.nan)).astype(np.float32)
            depth_ref = write_npy_arrayref(
                depth, self._rel("canonical", date, crop_id, "depth_gt.npy"), unit="meters"
            )

            # Normals GT (optional): stored OpenGL camera-frame, flipped to
            # OpenCV (negate y,z), the same frame as Hypersim GT and Metric3D
            # output. Convention verified to 0.08 deg vs depth-derived normals.
            normals_ref = None
            if normal_path.is_file():
                normals = opengl_cam_normals_to_opencv(
                    np.squeeze(np.load(normal_path)["normal"].astype(np.float32))
                )
                normals_ref = write_npy_arrayref(
                    normals,
                    self._rel("canonical", date, crop_id, "normals_gt.npy"),
                    unit="unit_vector",
                )

            camera = _derive_camera(camr_path, height, width)
            input_ref = imageref_for_existing(
                self._rel("perspective", "image-v1", "image-v1", date, f"{crop_id}_imag.jpg")
            )

            geometry = Geometry(depth_gt=depth_ref, normals_gt=normals_ref, camera=camera)
            provenance = {
                "role": "gt_validation",
                "gt_field": "depth_gt",
                # Fixed-geometry scene unit: each crop is a distinct yaw/pitch view
                # (distinct geometry), so the crop id is the scene, not the panorama.
                "scene_key": f"{SOURCE_ID}/{crop_id}",
                "crop_id": crop_id,
                "date": date,
                "fov_deg": str(round(camera.K[0][0])),  # focal px, for traceability
                # World up = +Z (confirmed: GeoCalib gravity matches Rt to 0.5/0.7
                # deg median over 40 crops). Enables geocalib_gravity_vs_gt.
                "world_up": "0,0,1",
                "normals_available": str(normal_path.is_file()),
            }
            emitted.add(crop_id)
            yield CanonicalPair(
                pair_id=stable_pair_id(SOURCE_ID, crop_id, "depth_gt"),
                source_id=SOURCE_ID,
                source_version=SOURCE_VERSION,
                pair_kind="modality",
                input=input_ref,
                output=input_ref,  # placeholder; depth render output is a viewer-slice nicety
                geometry=geometry,
                license=LICENSE,
                provenance=provenance,
            )
