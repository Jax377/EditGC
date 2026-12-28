"""Pin the two ScanNet++ conventions that a wrong guess would hide.

The depth renderer's whole correctness rests on the ray parameter returned by the
caster being planar Z, which is true only because `camera_rays` gives every ray a
camera-space direction with z == 1. Backends are free to normalise directions;
this asserts against a synthetic plane at a known depth instead of trusting one.
"""

from __future__ import annotations

import numpy as np
import pytest

from gconbench.data.scannetpp import camera_rays, quat_to_rotation, render_depth

K = np.array([[100.0, 0.0, 32.0], [0.0, 100.0, 24.0], [0.0, 0.0, 1.0]])
W, H = 64, 48


def _plane_ply(tmp_path, z: float):
    """A large square at world z = `z`, facing an identity-pose camera at the origin."""
    verts = np.array(
        [[-50.0, -50.0, z], [50.0, -50.0, z], [50.0, 50.0, z], [-50.0, 50.0, z]], dtype=np.float64
    )
    faces = np.array([[0, 1, 2], [0, 2, 3]], dtype=np.int32)
    path = tmp_path / "plane.ply"
    header = (
        "ply\nformat ascii 1.0\n"
        f"element vertex {len(verts)}\nproperty float x\nproperty float y\nproperty float z\n"
        f"element face {len(faces)}\nproperty list uchar int vertex_index\nend_header\n"
    )
    body = "".join(f"{x} {y} {zz}\n" for x, y, zz in verts)
    body += "".join(f"3 {a} {b} {c}\n" for a, b, c in faces)
    path.write_text(header + body, encoding="utf-8")
    return path


def test_camera_rays_have_unit_z_in_camera_space():
    """Identity pose: the ray directions are the camera-space directions themselves."""
    rays = camera_rays(K, np.eye(4), W, H)
    assert np.allclose(rays[..., 5], 1.0), "direction z must be exactly 1 (planar-Z parameter)"
    assert np.allclose(rays[..., :3], 0.0), "identity pose puts the camera at the origin"
    # centre pixel looks straight down +z
    assert rays[H // 2, W // 2, 3] == pytest.approx((W // 2 + 0.5 - 32.0) / 100.0)


def test_render_depth_returns_planar_z_not_ray_distance(tmp_path):
    """A fronto-parallel plane at z=3 must read 3.0 EVERYWHERE, including corners.

    Ray distance would grow towards the image corners; planar Z does not. This is
    the assertion that distinguishes the two.
    """
    o3d = pytest.importorskip("open3d")
    assert o3d is not None
    depth = render_depth(_plane_ply(tmp_path, 3.0), K, np.eye(4), W, H)
    assert np.isfinite(depth).all()
    assert depth == pytest.approx(3.0, abs=1e-4)


def test_render_depth_marks_misses_as_nan(tmp_path):
    """A camera looking away from the plane hits nothing, and holes are NaN."""
    pytest.importorskip("open3d")
    t_wc = np.eye(4)
    t_wc[:3, :3] = np.diag([1.0, -1.0, -1.0])  # 180 deg about x: look down -z
    depth = render_depth(_plane_ply(tmp_path, 3.0), K, t_wc, W, H)
    assert np.isnan(depth).all()


def test_render_depth_follows_camera_translation(tmp_path):
    """Moving the camera 1 m towards the plane must reduce depth by exactly 1 m."""
    pytest.importorskip("open3d")
    mesh = _plane_ply(tmp_path, 5.0)
    near = np.eye(4)
    near[2, 3] = -1.0  # world->camera translation: camera centre at world z = +1
    assert render_depth(mesh, K, np.eye(4), W, H) == pytest.approx(5.0, abs=1e-4)
    assert render_depth(mesh, K, near, W, H) == pytest.approx(4.0, abs=1e-4)


def test_quat_to_rotation_is_orthonormal_and_matches_identity():
    r = quat_to_rotation(1.0, 0.0, 0.0, 0.0)
    assert r == pytest.approx(np.eye(3))
    r = quat_to_rotation(0.5, 0.5, 0.5, 0.5)
    assert r @ r.T == pytest.approx(np.eye(3), abs=1e-12)
    assert np.linalg.det(r) == pytest.approx(1.0)


def _images_txt(tmp_path, names, *, observations: bool):
    """A COLMAP images.txt: two lines per image, the second holding POINTS2D.

    ScanNet++'s iPhone models are triangulated with zero observations, so that
    second line is EMPTY. The DSLR models carry thousands of points on it. Both
    are valid COLMAP; a parser that pairs lines only after dropping blanks reads
    the iPhone file at half rate.
    """
    lines = ["# Image list with two lines of data per image:", f"# Number of images: {len(names)}"]
    for i, name in enumerate(names):
        lines.append(f"{i} 1.0 0.0 0.0 0.0 {float(i)} 0.0 0.0 1 {name}")
        lines.append("12.0 13.0 -1 14.0 15.0 -1" if observations else "")
    path = tmp_path / f"images_{'obs' if observations else 'noobs'}.txt"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


@pytest.mark.parametrize("observations", [True, False])
def test_read_colmap_poses_reads_every_image(tmp_path, observations):
    """Every registered frame is loaded, with or without POINTS2D on line two."""
    from gconbench.data.scannetpp import read_colmap_poses

    names = [f"frame_{i:06d}.jpg" for i in range(0, 60, 10)]
    poses = read_colmap_poses(_images_txt(tmp_path, names, observations=observations))

    assert sorted(poses) == sorted(names)
    # identity rotation, translation (i, 0, 0): pins that the values come off the
    # image line and not off a shifted pairing.
    for i, name in enumerate(names):
        assert poses[name][:3, :3] == pytest.approx(np.eye(3))
        assert poses[name][:3, 3] == pytest.approx([float(i), 0.0, 0.0])


def test_read_colmap_poses_normalises_path_prefixed_names(tmp_path):
    """Some scenes prefix the iPhone frames with ``iphone/``; keys are basenames."""
    from gconbench.data.scannetpp import read_colmap_poses

    path = _images_txt(tmp_path, ["iphone/frame_000000.jpg"], observations=False)
    assert sorted(read_colmap_poses(path)) == ["frame_000000.jpg"]


def test_reproject_accepts_a_different_target_camera():
    """Cross-sensor pairs project into a camera with its OWN intrinsics.

    A DSLR frame reprojected into an undistorted iPhone camera must use the
    iPhone's K on the target side. The default (k_dst=None) must stay identical
    to the single-camera behaviour every existing adapter relies on.
    """
    from gconbench.data.renderers.gtwarp import reproject

    depth = np.full((16, 20), 4.0)
    k_src = np.array([[80.0, 0.0, 10.0], [0.0, 80.0, 8.0], [0.0, 0.0, 1.0]])
    rt = np.eye(4)[:3]

    u0, v0, z0 = reproject(depth, k_src, rt, rt)
    u1, v1, z1 = reproject(depth, k_src, rt, rt, k_dst=None)
    assert np.allclose(u0, u1, equal_nan=True) and np.allclose(v0, v1, equal_nan=True)
    assert np.allclose(z0, z1, equal_nan=True)

    # identity pose, target focal doubled about the same centre: the displacement
    # from the principal point doubles, exactly.
    k_dst = k_src.copy()
    k_dst[0, 0] *= 2
    k_dst[1, 1] *= 2
    u2, v2, _ = reproject(depth, k_src, rt, rt, k_dst=k_dst)
    assert u2 - k_dst[0, 2] == pytest.approx(2 * (u0 - k_src[0, 2]))
    assert v2 - k_dst[1, 2] == pytest.approx(2 * (v0 - k_src[1, 2]))


# 2026-10-11 ground-truth audit: cached depth grids must match the image resize


def test_cached_depth_grid_scales_each_axis_by_its_own_grid():
    """scannetpp_crossed_prep scaled the iPhone depth grid by 560/(2*cx) instead of
    560/W and rounded the height from cy, so depth and image were registered with
    different scale factors (up to 6.4 px at the far corner of the 560x560 training
    grid, 72 of 75 scenes). The DSLR side rounded the height to 373 rows but scaled
    K isotropically (0.5 px). The grid is (depth_width, round(H*depth_width/W)) and
    K is scaled per axis by the grid actually used (audit 2026-10-11)."""
    from gconbench.data.scannetpp import cached_depth_grid

    k_ip = np.array([[1436.36, 0.0, 958.34], [0.0, 1438.56, 722.485], [0.0, 0.0, 1.0]])
    ks, w, h = cached_depth_grid(k_ip, 1920, 1440, 560)
    assert (w, h) == (560, 420)
    assert np.isclose(ks[0, 0], 1436.36 * 560 / 1920)
    assert np.isclose(ks[1, 1], 1438.56 * 420 / 1440)
    assert np.isclose(ks[0, 2], 958.34 * 560 / 1920)
    assert np.isclose(ks[1, 2], 722.485 * 420 / 1440)
    assert ks[2, 2] == 1.0 and k_ip[0, 0] == 1436.36  # input untouched

    k_dslr = np.array([[464.82, 0.0, 876.0], [0.0, 465.31, 584.0], [0.0, 0.0, 1.0]])
    ks, w, h = cached_depth_grid(k_dslr, 1752, 1168, 560)
    assert (w, h) == (560, 373)
    assert np.isclose(ks[0, 0], 464.82 * 560 / 1752)
    assert np.isclose(ks[1, 1], 465.31 * 373 / 1168)  # NOT 560/1752
    assert np.isclose(ks[1, 2], 584.0 * 373 / 1168)


def test_undistort_source_mask_marks_the_black_corners():
    """cv2.undistort with the COLMAP K leaves corner pixels without a source (black)
    for the iPhone's barrel distortion; the crossed cell labelled them matchable
    (2.4 % of valid label pixels, audit 2026-10-11). The mask is True where the
    undistorted pixel has a source."""
    from gconbench.data.scannetpp import undistort_source_mask

    k = np.array([[1436.36, 0.0, 958.34], [0.0, 1438.56, 722.485], [0.0, 0.0, 1.0]])
    dist = np.array([0.064039, -0.0740057, -0.000240686, -0.00010271])
    m = undistort_source_mask(k, dist, 1920, 1440)
    assert m.shape == (1440, 1920) and m.dtype == bool
    assert not m[0, 0] and not m[-1, -1] and m[720, 960]
    assert 0.002 < 1.0 - m.mean() < 0.10
    assert undistort_source_mask(k, np.zeros(4), 1920, 1440).all()
