"""ScanNet++ pixel-centre conventions, fixed 2026-11-15.

1. The undistorted intrinsics (nerfstudio transforms_undistorted.json) follow ScanNet++'s
   toolkit, whose cv2 undistortion puts pixel centres at INTEGERS (cx = W/2 is pixel W/2's
   centre). The repo puts pixel i's centre at i + 0.5 (camera_rays, covis_strata, the SIFT
   screen). So load_scene returns K with (cx, cy) + 0.5, and the optical axis passes through
   pixel (cx_file, cy_file), not between two pixels. Measured: 758 exam and test pairs, the
   SIFT end-point median falls by 0.0041 px [0.0027, 0.0058] at + 0.5.
2. The ladder adapter's _label reprojects with gtwarp (integer pixel coordinates) a depth map
   whose rays went through i + 0.5: it must hand gtwarp K with (cx, cy) - 0.5 (after the
   1/4 scaling), so integer i is the ray the render cast.
"""

from __future__ import annotations

import json

import numpy as np
import pytest

from gconbench.data import scannetpp as SP  # noqa: N812


def _scene_dir(tmp_path, w=64, h=48, fl=50.0, cx=32.0, cy=24.0):
    root = tmp_path / "scene"
    (root / "dslr" / "nerfstudio").mkdir(parents=True)
    (root / "dslr" / "colmap").mkdir(parents=True)
    img = root / "dslr" / "resized_undistorted_images"
    img.mkdir(parents=True)
    (img / "DSC00001.JPG").write_bytes(b"x")
    meta = {"camera_model": "PINHOLE", "fl_x": fl, "fl_y": fl, "cx": cx, "cy": cy, "w": w, "h": h,
            "frames": [{"file_path": "DSC00001.JPG", "is_bad": False}]}  # fmt: skip
    (root / "dslr" / "nerfstudio" / "transforms_undistorted.json").write_text(json.dumps(meta))
    (root / "dslr" / "colmap" / "images.txt").write_text(
        "# header\n1 1 0 0 0 0 0 0 1 DSC00001.JPG\n\n", encoding="utf-8"
    )
    return root, meta


def test_load_scene_returns_k_in_the_half_pixel_convention(tmp_path):
    root, meta = _scene_dir(tmp_path)
    sc = SP.load_scene(root)
    assert sc.k[0, 2] == meta["cx"] + 0.5 and sc.k[1, 2] == meta["cy"] + 0.5
    assert sc.k[0, 0] == meta["fl_x"] and sc.k[1, 1] == meta["fl_y"]
    assert SP.PRINCIPAL_POINT_SHIFT == 0.5


def test_the_optical_axis_goes_through_the_toolkits_principal_pixel(tmp_path):
    """With the toolkit's integer-centred cx = W/2, pixel (W/2, H/2) IS the principal pixel;
    its ray must be the optical axis (direction (0, 0, 1) for an identity pose)."""
    root, meta = _scene_dir(tmp_path)
    sc = SP.load_scene(root)
    rays = SP.camera_rays(sc.k, np.eye(4), sc.width, sc.height)
    d = rays[int(meta["cy"]), int(meta["cx"]), 3:]
    assert np.allclose(d, [0.0, 0.0, 1.0], atol=1e-7)
    # the old reading put the axis on the corner between four pixels
    old = SP.camera_rays(np.array([[50.0, 0, 32.0], [0, 50.0, 24.0], [0, 0, 1]]), np.eye(4), 64, 48)
    assert np.allclose(old[24, 32, 3:], [0.5 / 50, 0.5 / 50, 1.0], atol=1e-7)


def test_adapter_label_uses_the_exact_convention(monkeypatch):
    """The adapter hands gtwarp.reproject K with (cx, cy) - 0.5; on an analytic forward dolly
    the label is the flow measured from the ray the render cast (i + 0.5)."""
    import gconbench.data.adapters.scannetpp_pairs as P  # noqa: N812

    seen = []
    real = P.reproject

    def spy(depth, k, *a, **kw):
        seen.append(np.asarray(k).copy())
        return real(depth, k, *a, **kw)

    monkeypatch.setattr(P, "reproject", spy)
    depth = np.full((30, 40), 5.0, dtype=np.float32)
    k = np.array([[30.0, 0, 20.0], [0, 30.0, 15.0], [0, 0, 1]])

    class F:
        def __init__(self, t):
            self.t_wc, self.mask = t, None

    t_b = np.eye(4)
    t_b[2, 3] = -1.0  # B one metre closer to the plane at 5 m
    stats = P.ScanNetPPPairsAdapter.__new__(P.ScanNetPPPairsAdapter)._label(
        None, depth, k, F(np.eye(4)), F(t_b)
    )
    assert np.allclose(seen[0][:2, 2], k[:2, 2] - 0.5) and np.allclose(seen[0][:2, :2], k[:2, :2])
    yy, xx = np.mgrid[0:30, 0:40]
    flow = np.hypot((xx + 0.5 - 20.0) / 4, (yy + 0.5 - 15.0) / 4)  # (X - c) / 4 at X = i + 0.5
    u = (xx + 0.5 - 20.0) * 1.25 + 20.0 - 0.5
    v = (yy + 0.5 - 15.0) * 1.25 + 15.0 - 0.5
    inside = (u >= 0) & (u < 39) & (v >= 0) & (v < 29)
    assert stats["flow_px"] / P._DOWNSCALE == pytest.approx(np.median(flow[inside]), abs=0.02)


def test_new_ladder_rows_carry_the_convention_marker():
    import gconbench.data.adapters.scannetpp_pairs as P  # noqa: N812

    assert P.K_CONVENTION == "issue34_k_plus_half"
