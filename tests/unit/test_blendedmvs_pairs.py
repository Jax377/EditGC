"""Parser + contract tests for scripts/training/blendedmvs_pairs.py against a
synthetic BlendedMVS-layout fixture (no real data needed). The geometry check
runs the emitted batch through romatch's get_gt_warp and verifies the labels
photometrically, same doctrine as test_extra_cells.py."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn.functional as F  # noqa: N812
from PIL import Image

# scripts/training/* import romatch (the upstream RoMa clone) at module level, so the
# whole module is unimportable without it. Skip rather than error the collection.
pytest.importorskip("romatch", reason="romatch not installed")

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts" / "training"))

import blendedmvs_pairs as bp
from romatch.utils.utils import get_gt_warp


def write_pfm(path: Path, arr: np.ndarray) -> None:
    h, w = arr.shape
    with open(path, "wb") as f:
        f.write(b"Pf\n")
        f.write(f"{w} {h}\n".encode())
        f.write(b"-1.0\n")
        np.flipud(arr).astype("<f4").tofile(f)


def test_pfm_roundtrip(tmp_path):
    rng = np.random.default_rng(0)
    arr = rng.uniform(1.0, 5.0, (12, 16)).astype(np.float32)
    write_pfm(tmp_path / "x.pfm", arr)
    assert np.array_equal(bp.read_pfm(tmp_path / "x.pfm"), arr)


def _cam_text(ext: np.ndarray, k: np.ndarray) -> str:
    lines = ["extrinsic"]
    lines += [" ".join(f"{v:.9f}" for v in row) for row in ext]
    lines += ["", "intrinsic"]
    lines += [" ".join(f"{v:.9f}" for v in row) for row in k]
    lines += ["", "1.0 0.01 128 3.0"]
    return "\n".join(lines) + "\n"


def test_cam_parser(tmp_path):
    ext = np.eye(4)
    ext[:3, 3] = [0.1, -0.2, 0.3]
    k = np.array([[100.0, 0, 32], [0, 100.0, 24], [0, 0, 1]])
    (tmp_path / "c.txt").write_text(_cam_text(ext, k))
    e2, k2 = bp.read_cam(tmp_path / "c.txt")
    assert np.allclose(e2, ext) and np.allclose(k2, k)


def test_pair_parser(tmp_path):
    (tmp_path / "pair.txt").write_text("2\n0\n3 1 120.5 2 60.0 3 0.0\n1\n1 0 99.0\n")
    pairs = bp.read_pairs(tmp_path / "pair.txt", top_k=2, min_score=0.0)
    assert pairs == [(0, 1), (0, 2), (1, 0)]  # score 0.0 and beyond top-k dropped


@pytest.fixture()
def bmvs_root(tmp_path):
    """Two views of a fronto-parallel textured plane at z=2 seen by camera 0 at
    origin and camera 1 shifted +x; analytic depth and poses are consistent."""
    w, h = 64, 48
    root = tmp_path / "bmvs"
    scene = root / "PID0"
    for d in ("blended_images", "cams", "rendered_depth_maps"):
        (scene / d).mkdir(parents=True)
    k = np.array([[80.0, 0, w / 2], [0, 80.0, h / 2], [0, 0, 1]])
    exts = [np.eye(4), np.eye(4)]
    exts[1][:3, 3] = [-0.4, 0.0, 0.0]  # world-to-cam: cam 1 sits at +0.4 in x
    uu, vv = np.meshgrid(np.arange(w), np.arange(h))
    for fid, ext in enumerate(exts):
        # texture must be a world-anchored pattern for the photometric check:
        # world x = (u - cx)/fx * z + cam_x
        cam_x = -ext[0, 3]
        world_x = (uu - k[0, 2]) / k[0, 0] * 2.0 + cam_x
        world_y = (vv - k[1, 2]) / k[1, 1] * 2.0
        img = np.clip(128 + 90 * np.sin(4 * world_x) + 60 * np.cos(5 * world_y), 0, 255)
        Image.fromarray(np.stack([img] * 3, -1).astype(np.uint8)).save(
            scene / "blended_images" / f"{fid:08d}.jpg", quality=97
        )
        write_pfm(
            scene / "rendered_depth_maps" / f"{fid:08d}.pfm", np.full((h, w), 2.0, dtype=np.float32)
        )
        (scene / "cams" / f"{fid:08d}_cam.txt").write_text(_cam_text(ext, k))
    (scene / "cams" / "pair.txt").write_text("2\n0\n1 1 100.0\n1\n1 0 100.0\n")
    return root


def test_item_contract_and_labels(bmvs_root):
    ds = bp.BlendedMVSPairs(bmvs_root, ht=48, wt=64)
    assert len(ds) == 2
    item = ds[0]
    assert item["im_A"].shape == (3, 48, 64)
    assert (item["im_A_depth"] > 0).all()
    x2, prob = get_gt_warp(
        item["im_A_depth"][None],
        item["im_B_depth"][None],
        item["T_1to2"][None],
        item["K1"][None],
        item["K2"][None],
    )
    assert prob.mean() > 0.5
    # the known geometry: shift of fx * 0.4 / z = 80*0.4/2 = 16 px in x
    xs = torch.linspace(-1 + 1 / 64, 1 - 1 / 64, 64)
    ys = torch.linspace(-1 + 1 / 48, 1 - 1 / 48, 48)
    gy, gx = torch.meshgrid(ys, xs, indexing="ij")
    px_dx = (x2[0, ..., 0] - gx) * 64 / 2
    px_dy = (x2[0, ..., 1] - gy) * 48 / 2
    m = prob[0] > 0
    assert abs(px_dx[m].mean().item() - (-16.0)) < 0.1
    assert px_dy[m].abs().max().item() < 0.1
    # photometric: world-anchored texture must line up under the labels
    b_at = F.grid_sample(
        item["im_B"][None], x2[..., :2].float(), mode="bilinear", align_corners=False
    )[0]
    diff = (b_at - item["im_A"]).abs().mean(dim=0)
    interior = m & (gx.abs() < 0.7) & (gy.abs() < 0.7)
    assert diff[interior].mean() < 0.08


def test_nonfinite_depth_becomes_zero(bmvs_root):
    """np.nan_to_num with defaults maps +-inf to +-float max (3.4e38 in float32),
    which romatch reads as a valid, absurdly distant surface instead of "no
    geometry". Every non-finite depth must become 0, the invalid marker the
    Hypersim and ScanNet++ loaders use."""
    scene = bmvs_root / "PID0"
    depth = np.full((48, 64), 2.0, dtype=np.float32)
    depth[0, 0] = np.inf
    depth[1, 1] = -np.inf
    depth[2, 2] = np.nan
    depth[10:20, 10:20] = np.inf  # a block, so it survives the resize
    write_pfm(scene / "rendered_depth_maps" / "00000000.pfm", depth)

    clean = bp.read_depth(scene / "rendered_depth_maps" / "00000000.pfm")
    assert np.isfinite(clean).all()
    assert clean[0, 0] == 0.0 and clean[1, 1] == 0.0 and clean[2, 2] == 0.0
    assert (clean[10:20, 10:20] == 0.0).all()
    assert np.array_equal(clean[30:, 30:], depth[30:, 30:])

    ds = bp.BlendedMVSPairs(bmvs_root, ht=48, wt=64)
    item = ds[0]
    d = item["im_A_depth"]
    assert torch.isfinite(d).all()
    assert d.max().item() <= 2.0 + 1e-5
    assert (d[12:18, 12:18] == 0.0).all()
