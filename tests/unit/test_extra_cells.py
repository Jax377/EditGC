"""Tests for the extra GeoWarp training cells (scripts/training/extra_cells.py)
and the texture-swap rebuild mode in hypersim_pairs.py.

The load-bearing checks run the emitted batches through romatch's REAL label
machinery (get_gt_warp) and verify the labels against pixels or analytic
geometry, so any pixel-convention or direction mistake fails here rather than
silently corrupting training."""

from __future__ import annotations

import random
import sys
from pathlib import Path

import h5py
import numpy as np
import pytest
import torch
import torch.nn.functional as F  # noqa: N812
from PIL import Image

# scripts/training/* import romatch (the upstream RoMa clone) at module level, so the
# whole module is unimportable without it. Skip rather than error the collection.
pytest.importorskip("romatch", reason="romatch not installed")

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts" / "training"))

import extra_cells as ec
import hypersim_pairs as hp
from romatch.utils.utils import get_gt_warp

# pure math: homography <-> plane+pose consistency


def test_homography_matches_plane_pose_projection():
    rng = random.Random(0)
    fx, fy, cx, cy = hp._intrinsics(64, 48)
    k = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]], dtype=np.float64)
    for _ in range(20):
        n, d, r, t = ec.sample_plane_pose(rng)
        h_mat = ec.homography_from_plane(k, r, t, n, d)
        n_b, d_b = ec.plane_in_cam_b(n, d, r, t)
        pix = np.array([[8.5, 6.5], [32.5, 24.5], [55.5, 41.5], [3.5, 44.5]])
        for u, v in pix:
            ray = np.linalg.inv(k) @ np.array([u, v, 1.0])
            z = d / (n @ ray)
            assert z > 0
            x_cam = z * ray
            assert abs(n @ x_cam - d) < 1e-9  # point is on the plane
            x_b = r @ x_cam + t
            proj = k @ x_b
            proj = proj[:2] / proj[2]
            hx = h_mat @ np.array([u, v, 1.0])
            hx = hx[:2] / hx[2]
            assert np.allclose(proj, hx, atol=1e-9)  # H == plane-induced warp
            # transformed depth matches the plane expressed in cam B
            ray_b = np.linalg.inv(k) @ np.array([*hx, 1.0])
            z_b_plane = d_b / (n_b @ ray_b)
            assert abs(x_b[2] - z_b_plane) < 1e-9


def test_plane_depth_positive_over_seeds():
    fx, fy, cx, cy = hp._intrinsics(64, 48)
    k = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]], dtype=np.float64)
    rng = random.Random(1)
    for _ in range(50):
        n, d, r, t = ec.sample_plane_pose(rng)
        depth_a, denom_a = ec.plane_depth(n, d, k, 48, 64)
        assert denom_a.min() > 0 and depth_a.min() > 0
        n_b, d_b = ec.plane_in_cam_b(n, d, r, t)
        depth_b, denom_b = ec.plane_depth(n_b, d_b, k, 48, 64)
        assert denom_b.min() > 0 and depth_b.min() > 0


def test_warp_image_linear_ramp_exact():
    # bilinear sampling of a linear function is exact at any sample position, so
    # the warped image must equal the ramp evaluated at the H-preimage coords.
    h, w = 48, 64
    uu, vv = np.meshgrid(np.arange(w) + 0.5, np.arange(h) + 0.5)
    ramp = (0.3 + 0.004 * uu + 0.006 * vv).astype(np.float32)
    img = torch.from_numpy(np.stack([ramp] * 3))
    fx, fy, cx, cy = hp._intrinsics(w, h)
    k = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]], dtype=np.float64)
    rng = random.Random(2)
    n, d, r, t = ec.sample_plane_pose(rng, mag=0.5)
    h_mat = ec.homography_from_plane(k, r, t, n, d)
    warped, valid = ec.warp_image_by_homography(img, h_mat)
    hinv = np.linalg.inv(h_mat)
    pts = np.stack([uu, vv, np.ones_like(uu)], -1) @ hinv.T
    xa = pts[..., :2] / pts[..., 2:3]
    expected = 0.3 + 0.004 * xa[..., 0] + 0.006 * xa[..., 1]
    m = valid.numpy() > 0
    assert m.mean() > 0.5  # the warp keeps most of the image
    assert np.abs(warped[0].numpy()[m] - expected[m]).max() < 1e-4


# fixtures


@pytest.fixture()
def multilum_root(tmp_path):
    root = tmp_path / "multilum_train"
    uu, vv = np.meshgrid(np.arange(96), np.arange(64))
    for s in ("sc_a", "sc_b"):
        d = root / s
        d.mkdir(parents=True)
        for i in range(3):
            base = 60 + 40 * np.sin(2 * np.pi * uu / 96) + 30 * (vv / 64) + 25 * i
            arr = np.clip(np.stack([base, base + 10, base + 20], -1), 0, 255).astype(np.uint8)
            Image.fromarray(arr).save(d / f"dir_{i}_mip2.jpg", quality=95)
    return root


def _write_h5(path: Path, arr: np.ndarray) -> None:
    with h5py.File(path, "w") as f:
        f.create_dataset("dataset", data=arr)


@pytest.fixture()
def hypersim_root(tmp_path):
    w, h = 24, 16
    root = tmp_path / "hypersim"
    scene = root / "scene"
    final = scene / "images" / "scene_cam_00_final_hdf5"
    geom = scene / "images" / "scene_cam_00_geometry_hdf5"
    detail = scene / "_detail"
    for p in (final, geom, detail / "cam_00"):
        p.mkdir(parents=True)
    (detail / "metadata_scene.csv").write_text(
        "parameter_name,parameter_value\nmeters_per_asset_unit,1.0\n"
    )
    (scene / ".downloaded").write_text("ok\n")
    uu, vv = np.meshgrid(np.arange(w), np.arange(h))
    refls = [
        0.1 + 0.8 * (uu / w),  # frame 0: x-ramp albedo
        0.1 + 0.8 * (vv / h),  # frame 1: y-ramp albedo
        np.full((h, w), 0.5),  # frame 2: flat albedo
    ]
    for i, r2d in enumerate(refls):
        refl = np.stack([r2d, r2d * 0.9 + 0.05, r2d * 0.8 + 0.1], -1).astype(np.float32)
        illum = np.full((h, w, 3), 1.0, dtype=np.float32) + 0.1 * (uu / w)[..., None].astype(
            np.float32
        )
        resid = np.full((h, w, 3), 0.05, dtype=np.float32)
        _write_h5(final / f"frame.{i:04d}.diffuse_reflectance.hdf5", refl)
        _write_h5(final / f"frame.{i:04d}.diffuse_illumination.hdf5", illum)
        _write_h5(final / f"frame.{i:04d}.residual.hdf5", resid)
        _write_h5(final / f"frame.{i:04d}.color.hdf5", refl * illum + resid)
        _write_h5(geom / f"frame.{i:04d}.depth_meters.hdf5", np.full((h, w), 2.0, dtype=np.float32))
    eye = np.stack([np.eye(3)] * 3)
    _write_h5(detail / "cam_00" / "camera_keyframe_orientations.hdf5", eye)
    _write_h5(detail / "cam_00" / "camera_keyframe_positions.hdf5", np.zeros((3, 3)))
    return root


# multilum zero-motion cell


def test_zero_motion_item_contract_and_identity_labels(multilum_root):
    ds = ec.MultilumZeroMotion(multilum_root, ht=64, wt=64, paste_p=0.0, seed=3)
    item = ds[0]
    assert set(item) >= {
        "im_A",
        "im_B",
        "im_A_depth",
        "im_B_depth",
        "nomatch_B",
        "K1",
        "K2",
        "T_1to2",
    }
    assert item["im_A"].shape == (3, 64, 64)
    assert torch.equal(item["T_1to2"], torch.eye(4))
    assert torch.equal(item["im_A_depth"], item["im_B_depth"])
    assert (item["im_A_depth"] > 0).all()
    assert item["im_A_identifier"] != item["im_B_identifier"]  # two illuminations
    x2, prob = get_gt_warp(
        item["im_A_depth"][None],
        item["im_B_depth"][None],
        item["T_1to2"][None],
        item["K1"][None],
        item["K2"][None],
    )
    w = 64
    xs = torch.linspace(-1 + 1 / w, 1 - 1 / w, w)
    gy, gx = torch.meshgrid(xs, xs, indexing="ij")
    p1 = torch.stack((gx, gy), dim=-1)
    px_err = (x2[0] - p1).norm(dim=-1) * w / 2
    assert prob[0, :-1, :-1].min() == 1  # covisible everywhere but romatch's last row/col
    assert px_err[prob[0] > 0].max() < 0.05  # identity warp


def test_zero_motion_paste_marks_nomatch(multilum_root):
    ds = ec.MultilumZeroMotion(multilum_root, ht=64, wt=64, paste_p=1.0, seed=4)
    item = ds[0]
    nm = item["nomatch_B"]
    assert nm.max() == 1 and 0 < nm.mean() < 0.5  # a real but partial patch


# homography cell: labels must match pixels through romatch itself


def test_homography_item_labels_match_pixels(multilum_root):
    ds = ec.HomographyPlanarPairs(
        multilum_root, ht=64, wt=64, seed=5, relight_p=0.0, paste_p=0.0, mag_range=(0.5, 0.5)
    )
    item = ds[0]
    w = 64
    x2, prob = get_gt_warp(
        item["im_A_depth"][None],
        item["im_B_depth"][None],
        item["T_1to2"][None],
        item["K1"][None],
        item["K2"][None],
    )
    nm = F.grid_sample(
        item["nomatch_B"][None, None], x2[..., :2].float(), mode="nearest", align_corners=False
    )[0, 0]
    ok = (prob[0] > 0) & (nm == 0)
    assert ok.float().mean() > 0.5
    # the warp must be non-trivial (otherwise the photometric check is vacuous)
    xs = torch.linspace(-1 + 1 / w, 1 - 1 / w, w)
    gy, gx = torch.meshgrid(xs, xs, indexing="ij")
    p1 = torch.stack((gx, gy), dim=-1)
    px_flow = (x2[0] - p1).norm(dim=-1) * w / 2
    assert px_flow[ok].median() > 1.0
    # photometric: im_B sampled at the labels == im_A at the grid (same source
    # image since relight_p=0; bilinear error only, smooth fixture)
    b_at_labels = F.grid_sample(
        item["im_B"][None], x2[..., :2].float(), mode="bilinear", align_corners=False
    )[0]
    diff = (b_at_labels - item["im_A"]).abs().mean(dim=0)
    assert diff[ok].mean() < 0.05  # normalized-image units
    assert (item["im_A_depth"] > 0).all() and (item["im_B_depth"] > 0).all()


def test_homography_relight_uses_other_illumination(multilum_root):
    ds = ec.HomographyPlanarPairs(multilum_root, ht=64, wt=64, seed=6, relight_p=1.0, paste_p=0.0)
    item = ds[0]
    a_illum = item["im_A_identifier"].rsplit("_homog", 1)[0]
    b_illum = item["im_B_identifier"].rsplit("_homog", 1)[0]
    assert a_illum != b_illum


def test_multilum_dev_building_excluded(tmp_path):
    root = tmp_path / "mm"
    for s in ("14n_office1", "aaa_room1"):
        d = root / s
        d.mkdir(parents=True)
        arr = np.full((16, 16, 3), 128, dtype=np.uint8)
        for i in range(2):
            Image.fromarray(arr).save(d / f"dir_{i}_mip2.jpg")
    assert ec.list_train_scenes(root) == ["aaa_room1"]
    (root / "everett_kitchen1").mkdir()
    with pytest.raises(ValueError):
        ec.list_train_scenes(root)


# hypersim texture-swap rebuild


def _mk_ds(hypersim_root, **kw):
    return hp.HypersimPairs(
        hypersim_root, ["scene"], ht=16, wt=16, strides=(1, 2), paste_p=0.0, **kw
    )


def test_rebuild_strip_returns_reflectance(hypersim_root):
    ds = _mk_ds(hypersim_root, rebuild_mode="strip")
    final = hypersim_root / "scene" / "images" / "scene_cam_00_final_hdf5"
    out = ds._rebuild(final, 0, random.Random(0))
    refl = hp._h5(final / "frame.0000.diffuse_reflectance.hdf5")
    assert np.allclose(out, refl)


def test_rebuild_relight_is_per_channel_gain(hypersim_root):
    ds = _mk_ds(hypersim_root, rebuild_mode="relight")
    final = hypersim_root / "scene" / "images" / "scene_cam_00_final_hdf5"
    refl = hp._h5(final / "frame.0000.diffuse_reflectance.hdf5")
    illum = hp._h5(final / "frame.0000.diffuse_illumination.hdf5")
    resid = hp._h5(final / "frame.0000.residual.hdf5")
    out = ds._rebuild(final, 0, random.Random(0))
    gain = (out - resid) / (refl * illum)
    for c in range(3):
        g = gain[..., c]
        assert g.std() < 1e-4  # constant per channel
        assert hp.RELIGHT_GAIN_RANGE[0] - 1e-3 <= g.mean() <= hp.RELIGHT_GAIN_RANGE[1] + 1e-3


def test_rebuild_swap_uses_donor_reflectance(hypersim_root):
    ds = _mk_ds(hypersim_root, rebuild_mode="swap")
    final = hypersim_root / "scene" / "images" / "scene_cam_00_final_hdf5"
    illum = hp._h5(final / "frame.0000.diffuse_illumination.hdf5")
    resid = hp._h5(final / "frame.0000.residual.hdf5")
    # donors are drawn from index first-frames: frames {0, 1} (pairs (0,1),(1,2),(0,2))
    cands = [
        hp._h5(final / f"frame.{i:04d}.diffuse_reflectance.hdf5") * illum + resid for i in (0, 1)
    ]
    seen = set()
    for k in range(20):  # 20 item rngs, as 20 items would draw
        out = ds._rebuild(final, 0, random.Random(7000 + k))
        matches = [i for i, c in enumerate(cands) if np.allclose(out, c, atol=1e-6)]
        assert matches, "swap output is not donor_refl * illum + resid for any donor"
        seen.update(matches)
    assert seen == {0, 1}  # both donors actually drawn


def test_zero_appearance_swap_item_geometry_untouched(hypersim_root):
    ds = _mk_ds(hypersim_root, rebuild_mode="swap", cells={"zero_appearance": 1.0}, seed=8)
    item = ds[0]
    assert torch.equal(item["T_1to2"], torch.eye(4))
    assert torch.equal(item["im_A_depth"], item["im_B_depth"])
    assert item["im_A"].shape == (3, 16, 16)
