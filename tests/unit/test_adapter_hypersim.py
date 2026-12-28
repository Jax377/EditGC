"""Hypersim adapter against a tiny synthetic on-disk scene.

Builds the real Hypersim directory shape (final + geometry hdf5, _detail camera
keyframes, metadata csv) at 2x2 and asserts the emitted CanonicalPair carries
ray->planar-Z depth (semantic -1 masked), OpenCV-flipped normals, and a derived
camera, all data-root-relative.
"""

from __future__ import annotations

import h5py
import numpy as np
import pytest

from gconbench.data.adapters.hypersim import HypersimAdapter, _world_to_cam_opencv
from gconbench.utils.paths import resolve_in_data

SCENE = "ai_test_001"
CAM = "cam_00"


def _h5w(path, arr):
    path.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(path, "w") as f:
        f.create_dataset("dataset", data=arr)


@pytest.fixture
def hypersim_root(tmp_path, monkeypatch):
    monkeypatch.setenv("GCONBENCH_DATA_ROOT", str(tmp_path))
    scene = tmp_path / "hypersim" / SCENE

    detail = scene / "_detail"
    detail.mkdir(parents=True)
    (detail / "metadata_scene.csv").write_text(
        "parameter_name,parameter_value\nmeters_per_asset_unit,0.0254\n", encoding="utf-8"
    )
    _h5w(detail / CAM / "camera_keyframe_orientations.hdf5", np.eye(3)[None])  # (1,3,3) identity
    _h5w(detail / CAM / "camera_keyframe_positions.hdf5", np.zeros((1, 3)))

    img = scene / "images"
    _h5w(
        img / f"scene_{CAM}_final_hdf5" / "frame.0000.color.hdf5",
        np.full((2, 2, 3), 5.0, dtype=np.float16),
    )
    geom = img / f"scene_{CAM}_geometry_hdf5"
    _h5w(geom / "frame.0000.depth_meters.hdf5", np.full((2, 2), 10.0, dtype=np.float16))
    _h5w(
        geom / "frame.0000.normal_cam.hdf5",
        np.tile(np.array([0.0, 1.0, 0.0], dtype=np.float16), (2, 2, 1)),
    )  # all "up"
    sem = np.zeros((2, 2), dtype=np.int16)
    sem[0, 0] = -1  # unlabeled -> masked in depth
    _h5w(geom / "frame.0000.semantic.hdf5", sem)
    return tmp_path / "hypersim"


def test_hypersim_adapter_emits_gt_pair(hypersim_root):
    pairs = list(HypersimAdapter(hypersim_root).pairs())
    assert len(pairs) == 1
    p = pairs[0]

    assert p.source_id == "hypersim"
    assert p.pair_kind == "modality"
    assert p.license == "CC-BY-SA-3.0"
    assert p.provenance["scene"] == SCENE
    assert p.provenance["intrinsics_source"] == "hypersim_default_fov60"

    # depth: ray distance -> planar Z (so < the raw ray value), sky/-1 -> NaN.
    depth = np.load(resolve_in_data(p.geometry.depth_gt.path))
    assert depth.shape == (2, 2)
    assert p.geometry.depth_gt.unit == "meters"
    assert np.isnan(depth[0, 0])  # semantic == -1
    assert np.isfinite(depth[1, 1]) and depth[1, 1] < 10.0  # planar Z below ray distance

    # normals: camera-frame "up" (0,1,0) -> OpenCV (0,-1,0) via y,z flip.
    normals = np.load(resolve_in_data(p.geometry.normals_gt.path))
    assert normals.shape == (2, 2, 3)
    np.testing.assert_allclose(normals[1, 1], [0.0, -1.0, 0.0], atol=1e-3)

    # camera: fx from default fov=60 at 2px = 1/tan(30deg); identity pose with
    # zero translation -> OpenCV flip diag(1,-1,-1).
    cam = p.geometry.camera
    assert cam.K[0][0] == pytest.approx(1.0 / np.tan(np.radians(30.0)), rel=1e-4)
    assert cam.Rt == [[1.0, 0.0, 0.0, 0.0], [0.0, -1.0, 0.0, 0.0], [0.0, 0.0, -1.0, 0.0]]

    assert p.input.channels == 3
    assert resolve_in_data(p.input.path).is_file()

    # world-up (+Z) for gravity-vs-GT, and the semantic region map for per-region.
    assert p.provenance["world_up"] == "0,0,1"
    assert p.provenance["region_map_kind"] == "hypersim_semantic"
    region = np.load(resolve_in_data(p.provenance["region_map_path"]))
    assert region.shape == (2, 2)
    assert int(region[0, 0]) == -1  # the unlabeled pixel


def test_hypersim_skips_corrupt_orientation(hypersim_root):
    # A non-rotation orientation (det != 1, an upstream Hypersim defect) must be
    # skipped, not crash the generator.
    bad = np.eye(3)[None].copy()
    bad[0, 0, 0] = 5.0  # det = 5, not a rotation
    _h5w(hypersim_root / SCENE / "_detail" / CAM / "camera_keyframe_orientations.hdf5", bad)
    assert list(HypersimAdapter(hypersim_root).pairs()) == []


def _rotation(axis, angle_deg):
    """Rodrigues rotation about a unit axis: an exact proper rotation."""
    a = np.asarray(axis, dtype=np.float64)
    a = a / np.linalg.norm(a)
    k = np.array([[0.0, -a[2], a[1]], [a[2], 0.0, -a[0]], [-a[1], a[0], 0.0]])
    t = np.radians(angle_deg)
    return np.eye(3) + np.sin(t) * k + (1.0 - np.cos(t)) * (k @ k)


def _orthonormality_error(m):
    return float(np.abs(m.T @ m - np.eye(3)).max())


def test_world_to_cam_accepts_proper_rotation():
    r = _rotation([0.3, -0.5, 0.8], 37.0)
    rt = np.asarray(_world_to_cam_opencv(r, [1.0, 2.0, 3.0], 0.5))
    # world->cam OpenCV: flip @ r^T, and the camera centre maps to the origin.
    np.testing.assert_allclose(rt[:, :3], np.diag([1.0, -1.0, -1.0]) @ r.T, atol=1e-12)
    np.testing.assert_allclose(rt[:, :3] @ np.array([0.5, 1.0, 1.5]) + rt[:, 3], 0.0, atol=1e-12)
    # Hypersim stores keyframes as float32: the rounding (up to 6e-4 on disk) must pass.
    r32 = r.astype(np.float32)
    _world_to_cam_opencv(r32, [0.0, 0.0, 0.0], 1.0)


def test_world_to_cam_rejects_uniformly_scaled_rotation():
    # ai_011_003 cam_01 keyframe 0 is a rotation scaled by 2.56 (det 16.78).
    with pytest.raises(ValueError, match="not a proper rotation"):
        _world_to_cam_opencv(2.56 * _rotation([0.0, 0.0, 1.0], 20.0), [0.0, 0.0, 0.0], 1.0)


def test_world_to_cam_rejects_det1_anisotropic_matrix():
    # The keyframe-0 defect the det-only check let through: det within 1e-3 of 1, but
    # R^T R - I off by 0.006 (the smallest error among the known cameras). Built as
    # R @ diag(a, 1/a, 1), so det is exactly 1 and max|M^T M - I| = a^2 - 1 = 0.006.
    a = np.sqrt(1.006)
    m = _rotation([1.0, 1.0, 0.0], 50.0) @ np.diag([a, 1.0 / a, 1.0])
    assert abs(np.linalg.det(m) - 1.0) < 1e-12
    assert _orthonormality_error(m) == pytest.approx(0.006, rel=1e-9)
    with pytest.raises(ValueError, match="not a proper rotation"):
        _world_to_cam_opencv(m, [0.0, 0.0, 0.0], 1.0)


def test_world_to_cam_tolerance_separates_float32_level_from_mild_defects():
    # Keyframe 0 of most cameras carries float32-level error (on disk at most 3.6e-6,
    # identity-rung flow ~0.003 px): it must pass. ai_043_005 cam_00 keyframe 0 sits at
    # 8.6e-5 and ai_034_003 cam_01 at 6.0e-4 (~0.07 and ~0.5 px of fake identity flow at
    # about 840 px per unit of error): both must fail.
    r = _rotation([0.2, 0.9, -0.4], 75.0)
    for err, ok in ((3.6e-6, True), (8.6e-5, False), (6.0e-4, False)):
        a = np.sqrt(1.0 + err)
        m = r @ np.diag([a, 1.0 / a, 1.0])
        assert _orthonormality_error(m) == pytest.approx(err, rel=1e-6)
        if ok:
            _world_to_cam_opencv(m, [0.0, 0.0, 0.0], 1.0)
        else:
            with pytest.raises(ValueError, match="not a proper rotation"):
                _world_to_cam_opencv(m, [0.0, 0.0, 0.0], 1.0)


def test_world_to_cam_rejects_reflection():
    # Orthonormal but det -1 (a mirror): still not a camera rotation.
    with pytest.raises(ValueError, match="not a proper rotation"):
        _world_to_cam_opencv(np.diag([1.0, 1.0, -1.0]), [0.0, 0.0, 0.0], 1.0)


def test_hypersim_skips_det1_anisotropic_orientation(hypersim_root):
    a = np.sqrt(1.006)
    bad = np.diag([a, 1.0 / a, 1.0])[None]
    _h5w(hypersim_root / SCENE / "_detail" / CAM / "camera_keyframe_orientations.hdf5", bad)
    assert list(HypersimAdapter(hypersim_root).pairs()) == []


def test_hypersim_adapter_skips_incomplete_scene(hypersim_root):
    # Remove the color frame: no input image, so the frame is dropped.
    (
        hypersim_root / SCENE / "images" / f"scene_{CAM}_final_hdf5" / "frame.0000.color.hdf5"
    ).unlink()
    assert list(HypersimAdapter(hypersim_root).pairs()) == []
