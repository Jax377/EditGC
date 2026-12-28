"""Check the SIFT pose screen on rendered pairs with known image geometry.

The true pose gives subpixel error. A 12% translation scale error exceeds
the threshold used to select ScanNet++ scenes."""

from __future__ import annotations

import re
import sys
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "scripts"))

import scannetpp_sift_epe as se  # noqa: E402

pytest.importorskip("open3d")
cv2 = pytest.importorskip("cv2")

K = np.array([[100.0, 0.0, 32.0], [0.0, 100.0, 24.0], [0.0, 0.0, 1.0]])
W, H = 64, 48


def _ply(path: Path, quads: list[np.ndarray]) -> Path:
    verts = np.concatenate(quads)
    faces = []
    for i in range(len(quads)):
        b = 4 * i
        faces += [(b, b + 1, b + 2), (b, b + 2, b + 3)]
    header = (
        "ply\nformat ascii 1.0\n"
        f"element vertex {len(verts)}\nproperty float x\nproperty float y\nproperty float z\n"
        f"element face {len(faces)}\nproperty list uchar int vertex_index\nend_header\n"
    )
    body = "".join(f"{x} {y} {z}\n" for x, y, z in verts)
    body += "".join(f"3 {a} {b} {c}\n" for a, b, c in faces)
    path.write_text(header + body, encoding="utf-8")
    return path


def _quad(cx, cy, z, half):
    return np.array(
        [[cx - half, cy - half, z], [cx + half, cy - half, z], [cx + half, cy + half, z],
         [cx - half, cy + half, z]]
    )  # fmt: skip


def _pose(centre, rot=None):
    """world -> camera (OpenCV) for a camera at `centre` with world->camera rotation `rot`."""
    t = np.eye(4)
    rot = np.eye(3) if rot is None else rot
    t[:3, :3] = rot
    t[:3, 3] = -rot @ np.asarray(centre, dtype=np.float64)
    return t


def test_identity_pose_lands_on_the_keypoint(tmp_path):
    mesh = _ply(tmp_path / "p.ply", [_quad(0, 0, 3.0, 50)])
    pts = np.array([[0.0, 0.0], [10.3, 20.7], [63.0, 47.0], [31.5, 23.5]])
    got = se.label_landing(mesh, K, np.eye(4), np.eye(4), pts, W, H)
    np.testing.assert_allclose(got, pts, atol=1e-4)


def test_translation_matches_the_plane_projection(tmp_path):
    # Plane z = 3, camera B 0.2 m to the right: a point at continuous pixel u lands at
    # u - fx * 0.2 / 3 (pixel centres at +0.5, as camera_rays casts them).
    mesh = _ply(tmp_path / "p.ply", [_quad(0, 0, 3.0, 50)])
    pts = np.array([[40.0, 10.0], [50.25, 30.5]])
    got = se.label_landing(mesh, K, np.eye(4), _pose([0.2, 0.0, 0.0]), pts, W, H)
    want = pts - np.array([100.0 * 0.2 / 3.0, 0.0])
    np.testing.assert_allclose(got, want, atol=1e-4)


def test_outside_b_and_no_surface_are_nan(tmp_path):
    mesh = _ply(tmp_path / "p.ply", [_quad(0, 0, 3.0, 50)])
    # B shifted 3 m: every landing leaves the 64 px frame
    got = se.label_landing(mesh, K, np.eye(4), _pose([3.0, 0.0, 0.0]), np.array([[5.0, 5.0]]), W, H)
    assert np.isnan(got).all()
    # A small patch only: a keypoint whose ray misses it has no surface
    mesh2 = _ply(tmp_path / "q.ply", [_quad(0, 0, 3.0, 0.1)])
    got = se.label_landing(
        mesh2, K, np.eye(4), np.eye(4), np.array([[1.0, 1.0], [31.5, 23.5]]), W, H
    )
    assert np.isnan(got[0]).all() and np.isfinite(got[1]).all()


def test_occluded_in_b_is_nan(tmp_path):
    # A at the origin sees P = (0, 0, 3) along its central ray; B at x = 0.3 m sees P
    # (inside its frame, at u = 22) through (0.15, 0, 1.5), where a small occluder sits
    # off A's ray.
    mesh = _ply(tmp_path / "p.ply", [_quad(0, 0, 3.0, 50), _quad(0.15, 0, 1.5, 0.05)])
    centre = np.array([[31.5, 23.5]])  # OpenCV coordinates of continuous (32, 24)
    t_b = _pose([0.3, 0.0, 0.0])
    assert np.isnan(se.label_landing(mesh, K, np.eye(4), t_b, centre, W, H)).all()
    mesh_free = _ply(tmp_path / "f.ply", [_quad(0, 0, 3.0, 50)])
    assert np.isfinite(se.label_landing(mesh_free, K, np.eye(4), t_b, centre, W, H)).all()


def _texture(seed=0, n=96):
    rng = np.random.default_rng(seed)
    t = rng.uniform(0, 255, (n, n)).astype(np.float32)
    t = cv2.resize(t, (n * 8, n * 8), interpolation=cv2.INTER_CUBIC)
    return cv2.GaussianBlur(t, (0, 0), 1.2)


def _render(tex, k, t_wc, w, h, z=3.0, extent=2.0):
    """Image of a textured plane z = `z` (texture spans [-extent, extent]^2 in world x, y)."""
    u, v = np.meshgrid(np.arange(w) + 0.5, np.arange(h) + 0.5)
    d = np.stack([(u - k[0, 2]) / k[0, 0], (v - k[1, 2]) / k[1, 1], np.ones_like(u)], -1)
    r, t = t_wc[:3, :3], t_wc[:3, 3]
    c = -r.T @ t
    dw = d @ r
    s = (z - c[2]) / dw[..., 2]
    x, y = c[0] + s * dw[..., 0], c[1] + s * dw[..., 1]
    n = tex.shape[0]
    mx = ((x + extent) / (2 * extent) * n - 0.5).astype(np.float32)
    my = ((y + extent) / (2 * extent) * n - 0.5).astype(np.float32)
    g = cv2.remap(tex, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
    return np.repeat(np.clip(g, 0, 255).astype(np.uint8)[..., None], 3, axis=2)


def test_true_pose_subpixel_scale_error_flagged(tmp_path):
    mesh = _ply(tmp_path / "p.ply", [_quad(0, 0, 3.0, 50)])
    k = np.array([[300.0, 0.0, 160.0], [0.0, 300.0, 120.0], [0.0, 0.0, 1.0]])
    w, h = 320, 240
    a5 = np.radians(2.0)
    rot = np.array([[np.cos(a5), 0, np.sin(a5)], [0, 1, 0], [-np.sin(a5), 0, np.cos(a5)]])
    t_a, t_b = np.eye(4), _pose([0.4, 0.05, 0.0], rot)
    tex = _texture()
    img_a, img_b = _render(tex, k, t_a, w, h), _render(tex, k, t_b, w, h)
    good = se.screen_pair(img_a, img_b, None, None, mesh, k, t_a, t_b)
    assert good["n_used"] >= se.MIN_USED
    assert good["epe_median"] < 0.5
    # the 0796447f4b mechanism: the label's translation is 12 % too short
    t_bad = t_b.copy()
    t_bad[:3, 3] /= 1.12
    bad = se.screen_pair(img_a, img_b, None, None, mesh, k, t_a, t_bad)
    assert bad["epe_median"] > se.GATE_PX


def test_anonymised_keypoints_are_not_used(tmp_path):
    mesh = _ply(tmp_path / "p.ply", [_quad(0, 0, 3.0, 50)])
    k = np.array([[300.0, 0.0, 160.0], [0.0, 300.0, 120.0], [0.0, 0.0, 1.0]])
    t_b = _pose([0.3, 0.0, 0.0])
    tex = _texture(1)
    img_a, img_b = _render(tex, k, np.eye(4), 320, 240), _render(tex, k, t_b, 320, 240)
    full = se.screen_pair(img_a, img_b, None, None, mesh, k, np.eye(4), t_b)
    mask = np.ones((240, 320), dtype=bool)
    mask[:, :160] = False  # left half anonymised in A
    half = se.screen_pair(img_a, img_b, mask, None, mesh, k, np.eye(4), t_b)
    assert 0 < half["n_used"] < full["n_used"]


def test_scene_verdict_applies_the_pose_qc_rule():
    # pass iff >= MIN_PAIRS well-matched pairs and median <= gate;
    # fewer well-matched pairs is unverifiable and fails
    ok = {"n_used": se.MIN_USED, "epe_median": 0.6}
    off = {"n_used": se.MIN_USED, "epe_median": 4.0}
    thin = {"n_used": se.MIN_USED - 1, "epe_median": 9.0}
    v = se.scene_verdict([ok] * 5)
    assert v["flags"] == [] and v["pass"] is True
    v = se.scene_verdict([off] * se.MIN_PAIRS)
    assert v["flags"] == ["epe"] and v["pass"] is False
    v = se.scene_verdict([ok] * (se.MIN_PAIRS - 1) + [thin] * 5)
    assert v["flags"] == ["unverifiable"] and v["pass"] is False
    assert se.scene_verdict([])["pass"] is False  # a scene with no pair at all
    v = se.scene_verdict([off, off, off, ok, thin])
    assert v["well_matched"] == 4 and v["median_epe_px"] == pytest.approx(4.0)
    assert v["pass"] is False


def test_gate_constants_mirror_scorer_camera_qc():
    src = (REPO / "scripts" / "scorer_camera_qc.py").read_text(encoding="utf-8")
    for name in ("GATE_PX", "MIN_USED", "MIN_PAIRS"):
        m = re.search(rf"^{name} = ([0-9.]+)$", src, re.M)
        assert m and float(m.group(1)) == float(getattr(se, name)), name
