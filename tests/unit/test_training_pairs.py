"""Parity: the self-contained IO helpers in scripts/training/hypersim_pairs.py must
match the gconbench adapter implementations they mirror (see its module docstring).
Pure-function checks on synthetic arrays; no data files needed."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest

# scripts/training/* import romatch (the upstream RoMa clone) at module level, so the
# whole module is unimportable without it. Skip rather than error the collection.
pytest.importorskip("romatch", reason="romatch not installed")

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts" / "training"))

import hypersim_pairs as hp

from gconbench.data.adapters._gt_io import ray_to_planar_z, tonemap_hdr
from gconbench.data.adapters.hypersim import _intrinsics, _world_to_cam_opencv


def test_intrinsics_parity():
    assert np.allclose(hp._intrinsics(1024, 768), _intrinsics(1024, 768))
    assert np.allclose(hp._intrinsics(640, 480), _intrinsics(640, 480))


def test_ray_to_planar_z_parity():
    rng = np.random.default_rng(0)
    depth = rng.uniform(0.5, 10.0, (48, 64)).astype(np.float32)
    fx, fy, cx, cy = _intrinsics(64, 48)
    assert np.allclose(
        hp._ray_to_planar_z(depth, fx, fy, cx, cy),
        ray_to_planar_z(depth, fx, fy, cx, cy),
        atol=1e-5,
    )


def test_world_to_cam_parity():
    rng = np.random.default_rng(1)
    # random valid rotation via QR
    q, _ = np.linalg.qr(rng.normal(size=(3, 3)))
    if np.linalg.det(q) < 0:
        q[:, 0] *= -1
    pos = rng.normal(size=3) * 5.0
    ours = hp._world_to_cam_opencv(q, pos, mpu=0.0254)
    theirs = np.asarray(_world_to_cam_opencv(q, pos, 0.0254))
    if theirs.shape == (3, 4):  # adapter may return 3x4; compare the common block
        assert np.allclose(ours[:3, :4], theirs, atol=1e-9)
    else:
        assert np.allclose(ours, theirs, atol=1e-9)


def test_tonemap_parity():
    rng = np.random.default_rng(2)
    hdr = (rng.uniform(0, 2.5, (32, 32, 3)) ** 2).astype(np.float32)
    assert np.array_equal(hp._tonemap_hdr(hdr), tonemap_hdr(hdr))


def _h5w(path, arr):
    import h5py

    path.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(path, "w") as f:
        f.create_dataset("dataset", data=arr)


def test_depth_z_keeps_unlabeled_geometry(tmp_path):
    """Regression for the 2026-10-10 audit finding: ``semantic == -1`` marks an
    UNLABELED pixel, not a missing one. Measured on 75 train frames (25 scenes):
    12.6 % of all pixels are semantic -1 with finite, plausible depth (median 6.35 m
    vs 6.07 m for labelled pixels), while every NaN-depth pixel is already
    semantic -1. Zeroing the depth there handed romatch a "no match" label on real
    geometry (mean 15.9 % of a frame in the identity cell, up to 91 %). The training
    loader must zero only non-finite depth; the four gates handle the rest."""
    geom = tmp_path / "scene_cam_00_geometry_hdf5"
    depth = np.full((4, 4), 10.0, dtype=np.float32)
    depth[3, 3] = np.nan  # no geometry: must become 0 (romatch convention)
    _h5w(geom / "frame.0000.depth_meters.hdf5", depth.astype(np.float16))
    sem = np.zeros((4, 4), dtype=np.int16)
    sem[0, 0] = -1  # unlabeled but finite depth: must survive
    sem[3, 3] = -1  # unlabeled AND no geometry
    _h5w(geom / "frame.0000.semantic.hdf5", sem)

    fx, fy, cx, cy = hp._intrinsics(4, 4)
    k_half = np.array([[fx, 0.0, cx + 0.5], [0.0, fy, cy + 0.5], [0.0, 0.0, 1.0]])
    z = hp.HypersimPairs._depth_z(None, geom, 0, k_half)
    expected = hp._ray_to_planar_z(
        np.nan_to_num(depth.astype(np.float16).astype(np.float32)), fx, fy, cx, cy
    )

    assert z[3, 3] == 0.0
    assert z[0, 0] > 0.0 and np.isfinite(z[0, 0])
    assert np.allclose(z[0, 0], expected[0, 0], atol=1e-4)
    assert (z[np.isfinite(depth)] > 0).all()


# 2026-10-11 ground-truth audit: keyframe-0 corruption and the romatch K convention


def test_corrupt_keyframes_flags_non_orthonormal_orientations_only():
    """Hypersim ships 24 cameras (of 175 on disk) whose keyframe-0 orientation is not
    a rotation: uniformly scaled copies (det 16.78, 227, 2e6, 0.125) and mildly
    anisotropic ones (det within 1e-3 of 1 but max|O O^T - I| 0.006 to 0.039). The
    eval adapter's det-only check misses the mild ones; the training loader had no
    check at all, so pairs (0,1) and (0,2) of those cameras got a scaled or sheared
    pose and romatch's gate 3 told the loss that a matchable frame had no
    counterpart."""
    r = np.eye(3)
    scaled = 2.56 * r  # det 16.78, the recorded ai_011_003 cam_01 case
    mild = np.diag([1.0118, 1.0, 0.9886])  # det 1.00027, orth err 0.02: ai_036_002 frame 0
    assert hp.corrupt_keyframes(np.stack([scaled, r, r])) == {0}
    assert hp.corrupt_keyframes(np.stack([mild, r, r])) == {0}
    assert hp.corrupt_keyframes(np.stack([r, r, r])) == set()
    assert hp.corrupt_keyframes(np.stack([r, scaled, mild])) == {1, 2}


def _synthetic_hypersim(root, orientations):
    """Three-frame scene with constant depth and the given keyframe orientations."""
    w, h = 24, 16
    scene = root / "ai_900_001"
    final = scene / "images" / "scene_cam_00_final_hdf5"
    geom = scene / "images" / "scene_cam_00_geometry_hdf5"
    detail = scene / "_detail"
    for p in (final, geom, detail / "cam_00"):
        p.mkdir(parents=True)
    (detail / "metadata_scene.csv").write_text(
        "parameter_name,parameter_value\nmeters_per_asset_unit,1.0\n"
    )
    (scene / ".downloaded").write_text("ok\n")
    for i in range(3):
        rgb = np.full((h, w, 3), 0.5 + 0.1 * i, dtype=np.float32)
        _h5w(final / f"frame.{i:04d}.color.hdf5", rgb)
        _h5w(final / f"frame.{i:04d}.diffuse_reflectance.hdf5", rgb)
        _h5w(final / f"frame.{i:04d}.diffuse_illumination.hdf5", np.ones_like(rgb))
        _h5w(final / f"frame.{i:04d}.residual.hdf5", np.zeros_like(rgb))
        _h5w(geom / f"frame.{i:04d}.depth_meters.hdf5", np.full((h, w), 2.0, dtype=np.float32))
        _h5w(geom / f"frame.{i:04d}.semantic.hdf5", np.zeros((h, w), dtype=np.int16))
    _h5w(detail / "cam_00" / "camera_keyframe_orientations.hdf5", np.asarray(orientations))
    _h5w(detail / "cam_00" / "camera_keyframe_positions.hdf5", np.zeros((3, 3)))
    return root


def test_index_skips_pairs_touching_a_corrupt_keyframe(tmp_path):
    eye = np.eye(3)
    root = _synthetic_hypersim(tmp_path / "hs", [2.56 * eye, eye, eye])
    ds = hp.HypersimPairs(root, ["ai_900_001"], ht=32, wt=32, strides=(1, 2))
    assert ds.index == [("ai_900_001", "cam_00", 1, 2)]  # (0,1) and (0,2) dropped
    clean = _synthetic_hypersim(tmp_path / "hs_clean", [eye, eye, eye])
    ds_clean = hp.HypersimPairs(clean, ["ai_900_001"], ht=32, wt=32, strides=(1, 2))
    assert len(ds_clean.index) == 3


def test_k_for_romatch_uses_half_integer_principal_point(tmp_path):
    """romatch's get_gt_warp places array index i at pixel coordinate i+0.5, so the
    K it receives must carry cx = W/2, cy = H/2. The ray->planar conversion keeps
    (W-1)/2 (integer-index convention, Hypersim's own). Handing the integer-index
    centre to romatch displaced every Hypersim motion label by 0.10 px mean at 560
    (up to 1.6 px on large-motion pairs; audit 2026-10-11)."""
    import torch

    eye = np.eye(3)
    root = _synthetic_hypersim(tmp_path / "hs", [eye, eye, eye])
    ds = hp.HypersimPairs(root, ["ai_900_001"], ht=32, wt=48, strides=(1,), paste_p=0.0)
    item = ds[0]
    assert float(item["K1"][0, 2]) == 48 / 2
    assert float(item["K1"][1, 2]) == 32 / 2
    assert torch.equal(item["K1"], item["K2"])


# 2026-10-11 ground-truth audit: per-scene cameras (Apple's official table)

M_DEFAULT = np.diag([np.tan(np.pi / 6), np.tan(np.pi / 6) * 768 / 1024, -1.0])
M_AI_024_001 = np.array(
    [
        [0.6501425929354918, 0.0, 0.0],
        [0.0, 0.43483481423466896, 0.0],
        [0.0, -0.22063367116274119, -1.126079965043012],
    ]
)


def test_scene_camera_default_matrix_is_the_pinhole():
    k, r = hp.scene_camera(M_DEFAULT, 1024, 768)
    assert np.allclose(k, [[886.81, 0, 512.0], [0, 886.81, 384.0], [0, 0, 1]], atol=0.01)
    assert np.allclose(r, np.eye(3), atol=1e-9)


def test_planar_depth_reduces_to_the_old_conversion_on_a_default_scene():
    rng = np.random.default_rng(0)
    d = rng.uniform(0.5, 10.0, (48, 64)).astype(np.float32)
    k, _ = hp.scene_camera(np.diag([np.tan(np.pi / 6), np.tan(np.pi / 6) * 48 / 64, -1.0]), 64, 48)
    fx, fy, cx, cy = hp._intrinsics(64, 48)
    assert np.allclose(hp._planar_z_eff(d, k), hp._ray_to_planar_z(d, fx, fy, cx, cy), atol=1e-4)


def test_recipe_matches_direct_official_projection_on_a_tilted_lens():
    """ai_024_001's lens (M21 != 0). The pinhole K_eff / rotated frame R_eff / Z_eff
    recipe must reproduce the direct M-based unproject-transform-project map."""
    w, h = 1024, 768
    k, r = hp.scene_camera(M_AI_024_001, w, h)
    rng = np.random.default_rng(1)
    i = rng.uniform(0, w, 400)
    j = rng.uniform(0, h, 400)
    d = rng.uniform(1.0, 6.0, 400)
    # a small relative pose in the OpenCV camera frame
    ax = np.array([0.02, -0.05, 0.01])
    th = np.linalg.norm(ax)
    kx = np.array([[0, -ax[2], ax[1]], [ax[2], 0, -ax[0]], [-ax[1], ax[0], 0]]) / th
    rot = np.eye(3) + np.sin(th) * kx + (1 - np.cos(th)) * kx @ kx
    t = np.array([0.3, -0.1, 0.2])
    # direct: official rays in the OpenCV frame
    q = hp._q_cv(M_AI_024_001, w, h)
    rays = np.stack([i, j, np.ones_like(i)], -1) @ q.T
    xa = rays / np.linalg.norm(rays, axis=-1, keepdims=True) * d[:, None]
    xb = xa @ rot.T + t
    pb = xb @ np.linalg.inv(q).T
    direct = pb[:, :2] / pb[:, 2:3]
    # recipe
    rays_k = np.stack([i, j, np.ones_like(i)], -1) @ np.linalg.inv(k).T
    z_eff = d * rays_k[:, 2] / np.linalg.norm(rays_k, axis=-1)
    rot_eff = r @ rot @ r.T
    t_eff = r @ t
    xa2 = rays_k * z_eff[:, None]
    xb2 = xa2 @ rot_eff.T + t_eff
    pb2 = xb2 @ k.T
    recipe = pb2[:, :2] / pb2[:, 2:3]
    assert np.abs(recipe - direct).max() < 1e-6


def test_loader_uses_the_scene_camera(tmp_path):
    eye = np.eye(3)
    root = _synthetic_hypersim(tmp_path / "hs", [eye, eye, eye])
    cams = {"scenes": {"ai_900_001": M_AI_024_001.tolist()}}
    cam_path = tmp_path / "cams.json"
    cam_path.write_text(json.dumps(cams), encoding="utf-8")
    ds = hp.HypersimPairs(
        root, ["ai_900_001"], ht=32, wt=48, strides=(1,), paste_p=0.0, cameras=cam_path
    )
    item = ds[0]
    k, r = hp.scene_camera(M_AI_024_001, 24, 16)
    k_exp = k.copy()
    k_exp[0] *= 48 / 24
    k_exp[1] *= 32 / 16
    assert np.allclose(item["K1"].numpy(), k_exp, atol=1e-3)
    assert not np.allclose(r, np.eye(3))  # the tilted lens rotates the label frame
    # identity keyframes: the composed relative pose is still the identity
    assert np.allclose(item["T_1to2"].numpy(), np.eye(4), atol=1e-6)
