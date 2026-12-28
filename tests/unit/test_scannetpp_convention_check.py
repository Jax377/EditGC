"""ScanNet++ convention check (scripts/scannetpp_convention_check.py): the principal-point sweep,
the exact-convention ladder label and the re-pick diff, on synthetic inputs. CPU only. The
sweep test needs open3d (a synthetic plane mesh); it is skipped without it."""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "scripts"))
sys.path.insert(0, str(REPO / "scripts" / "training"))

import scannetpp_convention_check as T  # noqa: E402, N812

H, W = 120, 180
K = np.array([[150.0, 0.0, W / 2], [0.0, 150.0, H / 2], [0.0, 0.0, 1.0]])


def _pose(yaw_deg=0.0, t=(0.0, 0.0, 0.0)) -> np.ndarray:
    a = math.radians(yaw_deg)
    r = np.array([[math.cos(a), 0, math.sin(a)], [0, 1, 0], [-math.sin(a), 0, math.cos(a)]])
    m = np.eye(4)
    m[:3, :3] = r
    m[:3, 3] = t
    return m


@pytest.fixture(scope="module")
def plane_mesh(tmp_path_factory):
    o3d = pytest.importorskip("open3d")
    z = 4.0
    v = np.array([[-20, -20, z], [20, -20, z], [20, 20, z], [-20, 20, z]], dtype=np.float64)
    tri = np.array([[0, 1, 2], [0, 2, 3]], dtype=np.int32)
    mesh = o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(v), o3d.utility.Vector3iVector(tri))
    path = tmp_path_factory.mktemp("mesh") / "plane.ply"
    o3d.io.write_triangle_mesh(str(path), mesh)
    return path


def test_sweep_finds_the_principal_point_the_photo_follows(plane_mesh):
    """B is rotated and moved, so the flow depends on (x - cx). The 'photo' matches are made
    with K + 0.5; the sweep over 0 / 0.25 / 0.5 / 0.75 must be exact at 0.5 only."""
    import scannetpp_sift_epe as S  # noqa: N812

    t_a, t_b = _pose(), _pose(yaw_deg=8.0, t=(0.3, 0.05, 0.2))
    gy, gx = np.mgrid[10 : H - 10 : 6, 10 : W - 10 : 6]
    pa = np.stack([gx.ravel(), gy.ravel()], -1).astype(np.float64)
    k_true = K.copy()
    k_true[:2, 2] += 0.5
    pb = S.label_landing(plane_mesh, k_true, t_a, t_b, pa, W, H)
    keep = np.isfinite(pb).all(1)
    pa, pb = pa[keep], pb[keep]
    assert len(pa) > 200
    res = T.sweep_pair(plane_mesh, K, t_a, t_b, pa, pb, None, None, W, H, (0.0, 0.25, 0.5, 0.75))
    assert res["n_common"] > 200
    assert res["med_0.5"] < 1e-4
    assert min(res["med_0"], res["med_0.25"], res["med_0.75"]) > 1e-3
    assert res["med_0.25"] < res["med_0"] and res["med_0.75"] > res["med_0.5"]


def test_summary_is_paired_per_rung_and_drops_poorly_matched_pairs():
    rows = []
    for i in range(40):
        rows.append({"pair_id": f"p{i}", "tier": "exam", "flow_target": 40.0 if i < 20 else 320.0,
                     "n_common": 100 if i != 0 else 10,
                     "med_0": 1.0 + 0.01 * i, "med_0.5": 1.0 + 0.01 * i - (0.1 if i >= 20 else 0.0)})  # fmt: skip
    t = T.summarize(pd.DataFrame(rows), shifts=(0.5,))
    r40 = t[(t.flow_target == "40") & (t["shift"] == 0.5)].iloc[0]
    assert r40.n == 19  # pair p0 has fewer than MIN_USED common inliers
    assert r40.median_delta == pytest.approx(0.0) and r40.lo == pytest.approx(0.0)
    r320 = t[(t.flow_target == "320") & (t["shift"] == 0.5)].iloc[0]
    assert r320.median_delta == pytest.approx(-0.1) and r320.hi == pytest.approx(-0.1)
    assert r320.share_better == 1.0
    assert set(t.flow_target) == {"40", "320", "all"}


def test_legacy_label_hands_gtwarp_the_k_it_is_given(monkeypatch):
    """LegacyLabelAdapter undoes the fix's - 0.5: gtwarp.reproject receives K unchanged, as the
    original adapter did (the fixed adapter's own convention is pinned in
    test_scannetpp_pixel_centre.py)."""
    seen = []
    import gconbench.data.adapters.scannetpp_pairs as P  # noqa: N812

    real = P.reproject

    def spy(depth, k, *a, **kw):
        seen.append(np.asarray(k).copy())
        return real(depth, k, *a, **kw)

    monkeypatch.setattr(P, "reproject", spy)
    depth = np.full((30, 40), 5.0, dtype=np.float32)
    k = np.array([[30.0, 0, 20.0], [0, 30.0, 15.0], [0, 0, 1]])

    class F:  # a frame stand-in
        def __init__(self, t):
            self.t_wc, self.mask = t, None

    a, b = F(_pose()), F(_pose(t=(0.0, 0.0, -1.0)))
    legacy = T.LegacyLabelAdapter.__new__(T.LegacyLabelAdapter)._label(None, depth, k, a, b)
    current = P.ScanNetPPPairsAdapter.__new__(P.ScanNetPPPairsAdapter)._label(None, depth, k, a, b)
    assert np.allclose(seen[0], k) and np.allclose(seen[1][:2, 2], k[:2, 2] - 0.5)
    # forward dolly by 1 m toward a plane at 5 m: legacy measured (i - c) / 4, now (i + 0.5 - c) / 4
    yy, xx = np.mgrid[0:30, 0:40]
    old = np.hypot((xx - 20.0) / 4, (yy - 15.0) / 4)
    assert legacy["flow_px"] / 4 == pytest.approx(np.median(old[_inside(xx, yy, 0.0)]), abs=0.02)
    assert legacy["flow_px"] != current["flow_px"]


def _inside(xx, yy, off):
    """The adapter's bounds (u in [0, w-1)) on its own coordinates for this dolly."""
    u = (xx + off - 20.0) * 1.25 + 20.0 - off
    v = (yy + off - 15.0) * 1.25 + 15.0 - off
    return (u >= 0) & (u < 39) & (v >= 0) & (v < 29)


def test_repick_diff_counts_changed_rows():
    old = [
        ("s", "A", "B", 20.0),
        ("s", "A", "C", 40.0),
        ("s", "D", "E", 80.0),
        ("s", "F", "G", 160.0),
    ]
    new = [
        ("s", "A", "B", 20.0),
        ("s", "A", "C", 80.0),
        ("s", "D", "H", 80.0),
        ("s", "F", "I", 320.0),
    ]
    d = T.repick_diff(old, new)
    assert d["unchanged"] == 1
    assert d["same_anchor_target_other_partner"] == 1  # (D, 80): E -> H
    assert d["pair_moved_rung"] == 1  # (A, C): 40 -> 80
    assert d["target_dropped"] == 2  # (A, 40) and (F, 160) are gone
    assert d["target_added"] == 2  # (A, 80) and (F, 320) are new
    assert d["old_rows_changed"] == 3
