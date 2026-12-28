"""EPE readout (scripts/geowarp_epe.py): the shrinkage guard's numerics on
synthetic pairs with known flow. CPU only: no model, no data files, no GPU.

Pinned here:
- on a NON-SQUARE pair EPE is 0 at the label, and k px for a warp shifted by k native px
  in x and, separately, in y (x converts by W/2, y by H/2: the anisotropy);
- the shrinkage ratio is 1 at the label and 0.8 for a warp scaled by 0.8;
- non-covisible pixels are excluded (out of frame and occluded);
- Hypersim GT: covis_strata's continuous flow equals the analytic flow of a dolly toward a
  plane (pixel centres at W/2, the convention of K_eff);
- HoliCity GT: on the native grid the continuous flow equals F1's unrounded u - p and the
  rendered flow equals rint(u) - p, covisibility is the splat's (B shows p);
- bands per pair, paired bootstrap joined on pair_id with a fresh rng(0), the flag rule,
  the reference identified by its sidecar, the seeded pair draw with the
  covisibility screen, and the CPU calibration readout on synthetic probe CSVs.
"""

# ruff: noqa: N806  (H, W, K: geometry names)
from __future__ import annotations

import json
import math
import random
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "scripts"))
sys.path.insert(0, str(REPO / "scripts" / "training"))

import geowarp_epe as E  # noqa: E402, N812
import geowarp_sens_visibility as V  # noqa: E402, N812
import geowarp_v2_fidelity as fid  # noqa: E402

# a non-square native pair, labels on a square model grid (v2 squashes to 640 x 640)
H, W = 64, 96
F_PX = 80.0
Z0 = 4.0
K = np.array([[F_PX, 0.0, W / 2.0], [0.0, F_PX, H / 2.0], [0.0, 0.0, 1.0]])
G = (40, 40)


def _plane(z: float = Z0) -> np.ndarray:
    return np.full((H, W), z, dtype=np.float32)


def _move(tx: float = 0.0, ty: float = 0.0, tz: float = 0.0) -> np.ndarray:
    """Camera B moved by (tx, ty, tz) in A's frame: a point X in A's camera is X - t in B's."""
    t = np.eye(4)
    t[:3, 3] = [-tx, -ty, -tz]
    return t


TZ = 0.6  # forward move of the test scene: the plane sits at Z0 - TZ in B


def _scene(occluder: bool = True):
    """A plane seen by a camera that moves sideways, down and forward; with an occluder in B."""
    t = _move(tx=0.25, ty=-0.12, tz=TZ)
    depth_b = _occluded_b() if occluder else _plane(Z0 - TZ)
    return E.hypersim_truth(_plane(), depth_b, t, K, G)


def _warp_from_disp(d_px: np.ndarray, w: int, h: int, fill=None) -> torch.Tensor:
    """The v1 layout (1, gh, 2gw, 4) whose A half moves every grid centre by d_px (native px)."""
    gh, gw = d_px.shape[:2]
    grid = E.grid_centres(gh, gw)
    d_n = d_px / np.array([w / 2.0, h / 2.0])
    if fill is not None:
        d_n = np.where(np.isfinite(d_n), d_n, fill)
    a_half = np.concatenate([grid, grid + d_n], axis=-1)
    b_half = np.concatenate([grid - d_n, grid], axis=-1)  # not read by the readout
    return torch.from_numpy(np.concatenate([a_half, b_half], axis=1)[None].astype(np.float32))


def _stats(truth, d_pred_px, cert=None):
    gh, gw = truth["d_true_px"].shape[:2]
    cert_full = np.ones((1, gh, 2 * gw), np.float32) if cert is None else cert
    warp = _warp_from_disp(np.nan_to_num(d_pred_px), truth["w"], truth["h"])
    d_px, c = E.pred_disp_px(warp, torch.from_numpy(cert_full), truth["w"], truth["h"])
    return E.epe_stats(d_px, truth["d_true_px"], truth["covis"], c)


# the four required tests
def test_epe_is_zero_at_the_label():
    tr = _scene()
    s = _stats(tr, tr["d_true_px"])
    assert s["n_covis"] > 500
    assert s["epe_med"] == pytest.approx(0.0, abs=2e-4)
    assert s["epe_med_conf"] == pytest.approx(0.0, abs=2e-4)
    assert s["frac_epe_lt1"] == 1.0
    assert s["coverage_conf"] == 1.0


@pytest.mark.parametrize("k", [0.5, 1.0, 2.5, 7.0])
def test_epe_is_k_for_a_k_px_shift_in_x_and_in_y_separately(k):
    tr = _scene()
    sx = _stats(tr, tr["d_true_px"] + np.array([k, 0.0]))
    sy = _stats(tr, tr["d_true_px"] + np.array([0.0, k]))
    # every covisible pixel is off by exactly k native px, so the median is k
    assert sx["epe_med"] == pytest.approx(k, abs=2e-4)
    assert sy["epe_med"] == pytest.approx(k, abs=2e-4)
    # one shared conversion would give k * W/H (or k * H/W) on one of the two axes
    assert abs(sy["epe_med"] - k * W / H) > 0.1


def test_shrinkage_ratio_is_one_at_the_label_and_scales_with_the_warp():
    tr = _scene()
    assert _stats(tr, tr["d_true_px"])["shrink"] == pytest.approx(1.0, abs=1e-4)
    s = _stats(tr, 0.8 * tr["d_true_px"])
    assert s["shrink"] == pytest.approx(0.8, abs=1e-4)
    assert s["n_shrink"] > 0
    # the ratio only counts pixels whose true flow is at least 0.5 px
    mag = np.linalg.norm(tr["d_true_px"], axis=-1)
    assert s["n_shrink"] == int((tr["covis"] & (mag >= 0.5)).sum())


def test_non_covisible_pixels_are_excluded():
    tr = _scene(occluder=True)
    strata, _ = V.covis_strata(
        _plane(), _occluded_b(), _move(tx=0.25, ty=-0.12, tz=TZ), K, K, grid=G
    )
    assert (strata == V.OUT_OF_FRAME).any() and (strata == V.OCCLUDED).any()
    assert np.array_equal(tr["covis"], strata == V.VISIBLE)
    garbage = tr["d_true_px"].copy()
    garbage[~tr["covis"]] = 500.0  # wildly wrong where there is no counterpart
    s_clean, s_garbage = _stats(tr, tr["d_true_px"]), _stats(tr, garbage)
    for key in ("epe_med", "epe_med_conf", "frac_epe_lt1", "shrink", "n_covis", "n_shrink"):
        assert s_garbage[key] == pytest.approx(s_clean[key], abs=2e-4)
    assert s_clean["n_covis"] == int((strata == V.VISIBLE).sum())


def _occluded_b():
    d = _plane(Z0 - TZ)
    d[20:34, 50:70] = (Z0 - TZ) / 3.0
    return d


# GT conventions
def test_hypersim_truth_equals_the_analytic_dolly_flow():
    """Forward dolly by tz toward a fronto-parallel plane: a pixel at X moves to
    cx + (X - cx) Z / (Z - tz), with X the half-integer (W/2-convention) pixel position."""
    tz = 0.5
    tr = E.hypersim_truth(_plane(), _plane(Z0 - tz), _move(tz=tz), K, G)
    grid = E.grid_centres(*G)
    X = W * (grid[..., 0] + 1) / 2
    Y = H * (grid[..., 1] + 1) / 2
    gain = tz / (Z0 - tz)
    want = np.stack(((X - W / 2) * gain, (Y - H / 2) * gain), axis=-1)
    m = tr["covis"]
    assert m.mean() > 0.6
    assert np.abs(tr["d_true_px"][m] - want[m]).max() < 1e-3
    # a (W-1)/2 principal point would be off by gain / 2 px everywhere: far outside the tolerance
    assert gain / 2 > 0.05


def test_hypersim_truth_is_zero_at_zero_motion_on_any_grid():
    for grid in ((40, 40), (17, 23), (H, W)):
        tr = E.hypersim_truth(_plane(), _plane(), np.eye(4), K, grid)
        assert tr["covis"].all()
        assert np.abs(tr["d_true_px"]).max() < 1e-4


def _holicity_scene(shift_m: float, h: int = 24, w: int = 32, sky_rows: int = 3):
    """gtwarp's convention: integer-centred pixels, cx = w/2."""
    depth = np.full((h, w), 10.0, dtype=np.float32)
    depth[:sky_rows] = np.nan
    k = np.array([[20.0, 0, w / 2], [0, 20.0, h / 2], [0, 0, 1]])
    rt = np.concatenate([np.eye(3), np.zeros((3, 1))], 1)
    rt_b = rt.copy()
    rt_b[0, 3] = -shift_m
    return depth, k, rt, rt_b


def test_holicity_truth_on_the_native_grid_equals_f1s_reprojection():
    gtwarp = fid.load_gtwarp()
    depth, k, rt, rt_b = _holicity_scene(shift_m=1.3)  # -2.6 px, rendered -3 px
    corr = fid.rendered_correspondence(gtwarp, depth, k, rt, rt_b)
    h, w = depth.shape
    tr = E.holicity_truth(corr, depth, k, rt, rt_b, (h, w))
    yy, xx = np.mgrid[0:h, 0:w]
    v = corr["valid"]
    assert np.array_equal(tr["covis"], v)
    assert np.abs(tr["d_true_px"][v][:, 0] - (corr["u"] - xx)[v]).max() < 1e-9
    assert np.abs(tr["d_true_px"][v][:, 1] - (corr["v"] - yy)[v]).max() < 1e-9
    assert np.allclose(tr["d_true_px"][v], [-2.6, 0.0], atol=1e-9)
    assert np.array_equal(tr["d_rend_px"][v], np.tile([-3.0, 0.0], (int(v.sum()), 1)))


def test_holicity_truth_on_a_coarser_model_grid_uses_the_nearest_pixel():
    gtwarp = fid.load_gtwarp()
    depth, k, rt, rt_b = _holicity_scene(shift_m=0.3)  # -0.6 px, rendered -1 px
    corr = fid.rendered_correspondence(gtwarp, depth, k, rt, rt_b)
    tr = E.holicity_truth(corr, depth, k, rt, rt_b, (16, 20))
    # covisibility from the splat at the nearest native pixel. Rows: the sky (native rows
    # 0-2 of 24) holds model rows whose centre y = 24 (2r + 1) / 32 < 3, i.e. r <= 1.
    # Columns: native column 0 leaves the frame (rint(-0.6) = -1); model column 0 has its
    # centre at x = 32 / 40 = 0.8, inside native column 0.
    assert not tr["covis"][:2].any() and not tr["covis"][:, 0].any()
    assert tr["covis"][2:, 1:].all()
    # continuous truth: exactly -0.6 px at every covisible centre; rendered: -1 px
    assert np.allclose(tr["d_true_px"][tr["covis"]], [-0.6, 0.0], atol=1e-9)
    assert np.array_equal(np.unique(tr["d_rend_px"][tr["covis"]], axis=0), [[-1.0, 0.0]])


def test_holicity_index_lookup_is_covis_stratas_depth_lookup():
    """The pixel whose splat flag is read is the pixel whose depth _project used."""
    rng = np.random.default_rng(3)
    depth = rng.uniform(5, 6, (24, 32)).astype(np.float32)
    idx = E.nearest_index((24, 32), (16, 20))
    pts = V._grid_points(16, 20, torch.float32).double()
    z = V._sample(torch.as_tensor(depth, dtype=torch.float64), pts, "nearest").numpy()
    assert np.array_equal(depth.reshape(-1)[idx.reshape(-1)], z)


# readout plumbing
def test_pred_disp_reads_the_a_half_and_checks_the_grid():
    tr = _scene()
    warp = _warp_from_disp(tr["d_true_px"], W, H)
    d, c = E.pred_disp_px(warp, torch.ones(1, *G[:1], 2 * G[1]), W, H)
    assert np.allclose(d[tr["covis"]], tr["d_true_px"][tr["covis"]], atol=2e-4)
    assert c.shape == G
    bad = warp.clone()
    bad[0, :, : G[1], :2] += 0.01  # the A grid is not the pixel-centre grid
    with pytest.raises(ValueError, match="pixel-centre grid"):
        E.pred_disp_px(bad, torch.ones(1, G[0], 2 * G[1]), W, H)


def test_confident_median_and_coverage():
    tr = _scene()
    gh, gw = G
    cert = np.ones((1, gh, 2 * gw), np.float32)
    cert[0, :, : gw // 2] = 0.2  # left half of A unconfident
    d = tr["d_true_px"].copy()
    d[:, : gw // 2] += np.array([3.0, 0.0])  # and wrong by 3 px there
    s = _stats(tr, d, cert)
    conf = tr["covis"].copy()
    conf[:, : gw // 2] = False
    assert s["coverage_conf"] == pytest.approx(conf.sum() / tr["covis"].sum())
    assert s["epe_med_conf"] == pytest.approx(0.0, abs=2e-4)
    assert s["frac_epe_lt1"] == pytest.approx(conf.sum() / tr["covis"].sum())


def test_no_covisible_pixel_gives_nan_not_zero():
    tr = _scene()
    tr["covis"][:] = False
    s = _stats(tr, tr["d_true_px"])
    assert s["n_covis"] == 0
    assert all(math.isnan(s[k]) for k in ("epe_med", "epe_med_conf", "shrink", "frac_epe_lt1"))


@pytest.mark.parametrize(
    ("mag", "band"),
    [(0.0, "lt3"), (2.999, "lt3"), (3.0, "3to8"), (7.99, "3to8"), (8.0, "8to20"),
     (20.0, "8to20"), (20.01, "gt20"), (160.0, "gt20"), (float("nan"), "nan")],
)  # fmt: skip
def test_band_edges(mag, band):
    assert E.band_of(mag) == band


def test_band_key_is_the_rung_for_holicity_and_the_true_median_otherwise():
    assert E.band_key("holicity", flow_target=20.0, true_med_px=20.6) == 20.0
    assert E.band_of(E.band_key("holicity", flow_target=20.0, true_med_px=20.6)) == "8to20"
    assert E.band_key("hypersim", flow_target=None, true_med_px=20.6) == 20.6
    assert E.band_key("scannetpp", flow_target=None, true_med_px=4.0) == 4.0


# pair draw
def _cands():
    out = []
    for vol in ("ai_001", "ai_006"):
        for sc in ("001", "002"):
            for cam in ("cam_00", "cam_01"):
                for a in range(40):
                    for s in (1, 2):
                        out.append((f"{vol}_{sc}", cam, a, a + s))
    return out


def _screen(c):
    a = c[2]
    return 0.05 if (a % 3 == 0) else 0.5  # one third of the candidates fail the screen


def test_pair_draw_takes_n_per_volume_and_stride_after_the_screen():
    pairs, stats = E.draw_pairs(_cands(), _screen, seed=0, n_per_cell=30, strides=(1, 2))
    assert len(pairs) == 2 * 2 * 30
    for vol in ("ai_001", "ai_006"):
        for s in (1, 2):
            cell = [p for p in pairs if p["volume"] == vol and p["stride"] == s]
            assert len(cell) == 30
            assert stats[vol][str(s)]["picked"] == 30
    assert all(p["vis_frac_screen"] >= 0.10 for p in pairs)
    assert all(p["frame_a"] % 3 != 0 for p in pairs)
    assert len({p["pair_id"] for p in pairs}) == len(pairs)
    assert all(p["frame_b"] - p["frame_a"] == p["stride"] for p in pairs)


def test_pair_draw_is_seeded_and_independent_of_the_candidate_order():
    a, _ = E.draw_pairs(_cands(), _screen, seed=0, n_per_cell=30, strides=(1, 2))
    shuffled = _cands()
    random.Random(9).shuffle(shuffled)
    b, _ = E.draw_pairs(shuffled, _screen, seed=0, n_per_cell=30, strides=(1, 2))
    c, _ = E.draw_pairs(_cands(), _screen, seed=1, n_per_cell=30, strides=(1, 2))
    assert [p["pair_id"] for p in a] == [p["pair_id"] for p in b]
    assert [p["pair_id"] for p in a] != [p["pair_id"] for p in c]


def test_pair_draw_refuses_a_short_cell():
    with pytest.raises(ValueError, match="ai_001 stride 1"):
        E.draw_pairs(_cands(), lambda c: 0.0 if c[0].startswith("ai_001") else 0.5, 0, 30, (1, 2))


# pairing and the flag
def _frame(values: dict[str, list[float]], ids, pop="hypersim", band="3to8") -> pd.DataFrame:
    df = pd.DataFrame(values, index=pd.Index(ids, name="pair_id"))
    df["population"] = pop
    df["band"] = band
    df["true_med_px"] = 5.0
    df["scene"] = [f"s{i % 6}" for i in range(len(df))]  # the bootstrap's clusters
    return df


def test_paired_comparison_joins_on_pair_id_with_a_fresh_rng():
    rng = np.random.default_rng(1)
    ids = [f"p{i:03d}" for i in range(60)]
    ref_epe = rng.uniform(0.5, 1.5, 60)
    ref = _frame({"epe_med": ref_epe, "shrink": np.full(60, 0.99)}, ids)
    oth_vals = {"epe_med": ref_epe + 0.2, "shrink": np.full(60, 0.95)}
    oth = _frame(oth_vals, ids).iloc[::-1]  # another order
    extra = _frame({"epe_med": [9.0], "shrink": [0.1]}, ["zzz"])  # not in the reference
    oth = pd.concat([oth, extra])
    t1 = E.paired_table(ref, oth, ("epe_med", "shrink"))
    t2 = E.paired_table(ref, oth, ("epe_med", "shrink"))
    pd.testing.assert_frame_equal(t1, t2)  # each cell has its own rng(0): reproducible
    row = t1[(t1.band == "3to8") & (t1.stat == "epe_med")].iloc[0]
    assert row.n == 60
    # paired on pair_id, every draw is exactly +0.2; a positional join would spread the CI
    assert row.delta == pytest.approx(0.2, abs=1e-9)
    assert row.lo == pytest.approx(0.2, abs=1e-9) and row.hi == pytest.approx(0.2, abs=1e-9)
    srow = t1[(t1.band == "3to8") & (t1.stat == "shrink")].iloc[0]
    assert srow.delta == pytest.approx(-0.04, abs=1e-9)
    assert srow.lo == pytest.approx(-0.04, abs=1e-9) and srow.hi == pytest.approx(-0.04, abs=1e-9)
    assert set(t1.band) == {"3to8", "all"}


def test_paired_comparison_drops_pairs_missing_on_either_side():
    ids = [f"p{i:03d}" for i in range(40)]
    ref = _frame({"epe_med_conf": np.r_[np.full(39, 1.0), np.nan]}, ids)
    oth = _frame({"epe_med_conf": np.r_[np.nan, np.full(39, 1.5)]}, ids)
    t = E.paired_table(ref, oth, ("epe_med_conf",))
    row = t[(t.band == "3to8")].iloc[0]
    assert row.n == 38 and row.delta == pytest.approx(0.5)


def test_paired_comparison_refuses_different_ground_truth():
    ids = [f"p{i:03d}" for i in range(10)]
    ref = _frame({"epe_med": np.ones(10)}, ids)
    oth = _frame({"epe_med": np.ones(10)}, ids)
    oth.loc["p003", "true_med_px"] = 5.1
    with pytest.raises(ValueError, match="ground truth"):
        E.paired_table(ref, oth, ("epe_med",))


def _table(rows):
    return pd.DataFrame(rows, columns=["population", "band", "stat", "n", "delta", "lo", "hi"])


def test_flag_rule():
    t = _table(
        [
            ("hypersim", "3to8", "epe_med", 60, 0.1, 0.02, 0.2),  # worse: flag
            ("hypersim", "3to8", "shrink", 60, -0.01, -0.02, -0.001),  # lower: flag
            ("hypersim", "lt3", "epe_med", 60, 0.1, -0.01, 0.2),  # CI covers 0: no flag
            ("hypersim", "lt3", "shrink", 60, 0.02, 0.01, 0.03),  # higher: no flag
            ("hypersim", "8to20", "shrink", 60, -0.01, -0.03, 0.01),  # covers 0: no flag
            ("hypersim", "8to20", "epe_med", 60, -0.1, -0.2, -0.01),  # better: no flag
            ("holicity", "gt20", "epe_med", 29, 0.5, 0.2, 0.9),  # < 30 pairs: not read
            ("holicity", "all", "epe_med", 500, 0.5, 0.2, 0.9),  # "all" is not a band
            ("holicity", "8to20", "epe_med_conf", 450, 0.5, 0.2, 0.9),  # not a flag stat
            ("holicity", "8to20", "epe_med_rend", 450, 0.5, 0.2, 0.9),  # information only
        ]
    )
    f = E.flag_rule(t)
    assert [(x["population"], x["band"], x["stat"]) for x in f] == [
        ("hypersim", "3to8", "epe_med"),
        ("hypersim", "3to8", "shrink"),
    ]


# the reference
def _meta(**over):
    m = {
        "kind": "raw",
        "res": 640,
        "grid": "native",
        "v1_oob": True,
        "base_sha256": E.ROMAV2_BASE_SHA256,
        "weights_sha256": None,
        "model_kind": "base",
    }
    m.update(over)
    return m


def test_reference_is_identified_by_its_sidecar_not_its_tag():
    E.check_reference_meta(_meta())
    for bad, msg in (
        ({"res": 560}, "640"),
        ({"weights_sha256": "a" * 64}, "untrained"),
        ({"kind": "finetune"}, "untrained"),
        ({"base_sha256": "0" * 64}, "2.0.1"),
        ({"grid": "560"}, "native"),
        ({"v1_oob": False}, "v1_oob"),
    ):
        with pytest.raises(ValueError, match=msg):
            E.check_reference_meta(_meta(**bad))


# CPU calibration readout
def _probe_csv(rows) -> pd.DataFrame:
    cols = ["pair_id", "run", "polarity", "flow_target", "warp_magnitude"]
    cols += ["disp_med_conf", "disp_med_top25"]
    return pd.DataFrame(rows, columns=cols)


def test_calibration_readout_is_exact_on_square_images():
    # 512 x 512: 1 normalized unit = 256 px in both axes
    rows = [
        ("a", "holicity_warp", "negative", 5.0, 5.1, 5.1 / 256, 5.1 * 0.9 / 256),
        ("b", "holicity_warp", "negative", 5.0, 5.0, 5.0 / 256, 4.5 / 256),
        ("c", "holicity_warp", "negative", 20.0, 20.4, 20.4 / 256, 20.4 * 0.9 / 256),
        ("z", "holicity_warp", "negative", 0.0, 0.0, 0.0001, 0.0001),  # zero rung: no ratio
        ("p", "holicity_warp", "positive", 0.0, 0.0, 0.0001, 0.0001),
    ]
    sizes = {k: (512, 512) for k in "abczp"}
    t = E.calibration_readout(_probe_csv(rows), sizes)
    r = t[(t.band == "3to8") & (t.col == "disp_med_conf")].iloc[0]
    assert r.n == 2 and bool(r.unit_exact)
    assert r.median_ratio_w2 == pytest.approx(1.0) and r.median_ratio_h2 == pytest.approx(1.0)
    assert r.bias_w2 == pytest.approx(0.0) and r.mad_w2 == pytest.approx(0.0)
    r25 = t[(t.band == "3to8") & (t.col == "disp_med_top25")].iloc[0]
    assert r25.median_ratio_w2 == pytest.approx(0.9)
    assert set(t.band) == {"3to8", "8to20", "all"}
    assert int(t[(t.band == "all") & (t.col == "disp_med_conf")].iloc[0].n) == 3


def test_calibration_readout_reports_both_bounds_on_non_square_images():
    # 1024 x 768: a purely horizontal 10 px move is 10/512 normalized, a vertical one 10/384
    rows = [
        ("h", "hypersim_ladder_v2", "negative", 8.0, 10.0, 10 / 512, 10 / 512),
        ("v", "hypersim_ladder_v2", "negative", 8.0, 10.0, 10 / 384, 10 / 384),
    ]
    t = E.calibration_readout(_probe_csv(rows), {"h": (1024, 768), "v": (1024, 768)})
    r = t[(t.band == "8to20") & (t.col == "disp_med_conf")].iloc[0]
    assert not bool(r.unit_exact)
    # the horizontal pair is exact under W/2, the vertical one under H/2
    assert r.median_ratio_w2 == pytest.approx((1.0 + 512 / 384) / 2)
    assert r.median_ratio_h2 == pytest.approx((384 / 512 + 1.0) / 2)
    assert r.mad_w2 == pytest.approx(abs(512 / 384 - 1) / 2)


def test_calibration_readout_needs_every_size():
    rows = [("a", "x", "negative", 5.0, 5.0, 0.02, 0.02)]
    with pytest.raises(KeyError, match="a"):
        E.calibration_readout(_probe_csv(rows), {})


def test_probe_csvs_of_the_rounds_are_refused_without_the_decision(tmp_path):
    p = E.REPO / "runs" / "geowarp_v2" / "probe_scores_x.csv"
    with pytest.raises(SystemExit, match="round decision"):
        E.check_probe_csv_allowed(p, decision_recorded=False)
    E.check_probe_csv_allowed(p, decision_recorded=True)
    E.check_probe_csv_allowed(tmp_path / "synthetic.csv", decision_recorded=False)


# the scoring loop
class _FakeModel:
    """Returns the v1-layout warp of a fixed displacement field (the scene's truth)."""

    def __init__(self, d_px, w, h):
        self.warp = _warp_from_disp(d_px, w, h)
        self.cert = torch.ones(1, self.warp.shape[1], self.warp.shape[2])
        self.pending = 0

    def submit(self, im_a, im_b):
        assert self.pending == 0
        self.pending += 1

    def collect(self):
        self.pending -= 1
        return self.warp, self.cert


class _FakePop:
    name = "hypersim"

    def __init__(self, truth, n=3, fail_at=None):
        self.truth_, self.n, self.fail_at = truth, n, fail_at

    def jobs(self, limit=None):
        from PIL import Image

        for i in range(self.n):

            def images():
                im = Image.fromarray(np.zeros((H, W, 3), np.uint8))
                return im, im

            def truth(grid, i=i):
                if i == self.fail_at:
                    raise E.UnverifiedError(f"pair {i}: image_equal False")
                return self.truth_

            meta = {"population": self.name, "scene": "s", "cam": "c", "frame_a": i,
                    "frame_b": i + 1, "stride": 1, "flow_target": "", "band": "3to8",
                    "note": ""}  # fmt: skip
            yield E.Job(f"p{i}", meta, images, truth)


def test_score_writes_one_row_per_pair_and_resumes(tmp_path):
    tr = _scene()
    model = _FakeModel(tr["d_true_px"], W, H)
    out = tmp_path / "epe_x.csv"
    E.check_sidecar(out, {"tag": "x"})
    r = E.score(model, "x", G, [_FakePop(tr)], out, None, 0)
    assert r["scored"] == 3 and model.pending == 0
    df = E.read_scores(out)
    assert list(df.index) == ["p0", "p1", "p2"]
    assert (df["epe_med"] < 2e-4).all() and np.allclose(df["shrink"], 1.0, atol=1e-4)
    assert (df["grid"] == G[0]).all() and (df["w"] == W).all()
    r2 = E.score(model, "x", G, [_FakePop(tr)], out, None, 0)
    assert r2["scored"] == 0 and r2["skipped"] == 3
    E.check_sidecar(out, {"tag": "x"})
    with pytest.raises(SystemExit, match="sidecar differs"):
        E.check_sidecar(out, {"tag": "y"})


def test_an_unverified_pair_stops_the_run_with_nothing_pending(tmp_path):
    tr = _scene()
    model = _FakeModel(tr["d_true_px"], W, H)
    with pytest.raises(SystemExit, match="did not reproduce"):
        E.score(model, "x", G, [_FakePop(tr, fail_at=1)], tmp_path / "e.csv", None, 0)
    assert model.pending == 0
    assert list(E.read_scores(tmp_path / "e.csv").index) == ["p0"]


# low-band top-ups
def _index_rows():
    """(scene, cam, a, b, vis_frac_112, true_med_640) rows of a fake full-index scan."""
    rows = []
    # band 3to8: 12 in ai_001, 40 in ai_006, 3 in ai_011 (55 in all)
    for vol, n in (("ai_001", 12), ("ai_006", 40), ("ai_011", 3)):
        rows += [(f"{vol}_001", "cam_00", i, i + 1, 0.5, 5.0) for i in range(n)]
    # band lt3: 20 in all, too few
    rows += [("ai_016_001", "cam_00", i, i + 2, 0.5, 1.0) for i in range(20)]
    # band 8to20: 50 pairs but 30 of them fail the screen
    rows += [("ai_021_001", "cam_01", i, i + 1, 0.05 if i < 30 else 0.4, 10.0) for i in range(50)]
    rows += [("ai_001_002", "cam_00", i, i + 1, 0.5, 80.0) for i in range(100)]  # gt20
    return rows


def test_topup_spreads_30_pairs_over_volumes_as_evenly_as_the_band_allows():
    picks = E.draw_topup(_index_rows(), "3to8", seed=0)
    assert len(picks) == 30
    per_vol = {}
    for p in picks:
        per_vol[p["volume"]] = per_vol.get(p["volume"], 0) + 1
        assert p["topup"] == "3to8" and p["vis_frac_screen"] >= 0.10
    # 30 over three volumes holding 12, 40, 3: ai_011 gives all 3, the rest split 12/15
    assert per_vol == {"ai_001": 12, "ai_006": 15, "ai_011": 3}
    assert len({p["pair_id"] for p in picks}) == 30
    assert picks == E.draw_topup(list(reversed(_index_rows())), "3to8", seed=0)
    assert picks != E.draw_topup(_index_rows(), "3to8", seed=1)


def test_topup_applies_the_screen_and_skips_short_bands():
    assert E.draw_topup(_index_rows(), "lt3", seed=0) == []  # 20 < 30: HoliCity only
    assert E.draw_topup(_index_rows(), "8to20", seed=0) == []  # 50 candidates, 20 pass
    rows = [r for r in _index_rows() if r[5] == 10.0]
    rows += [("ai_021_001", "cam_02", i, i + 1, 0.4, 10.0) for i in range(10)]  # now 30 pass
    picks = E.draw_topup(rows, "8to20", seed=0)
    assert len(picks) == 30 and all(p["vis_frac_screen"] >= 0.10 for p in picks)


def test_even_quota():
    assert E.even_quota({"a": 12, "b": 40, "c": 3}, 30) == {"a": 12, "b": 15, "c": 3}
    assert E.even_quota({"a": 100, "b": 100, "c": 100}, 30) == {"a": 10, "b": 10, "c": 10}
    assert E.even_quota({"a": 100, "b": 100, "c": 100, "d": 100}, 30) == {
        "a": 8, "b": 8, "c": 7, "d": 7}  # fmt: skip
    with pytest.raises(ValueError, match="only 5"):
        E.even_quota({"a": 2, "b": 3}, 30)


# additional cases
def test_shrinkage_ratio_is_computed_in_native_px_not_normalized_units():
    """An x-only offset on a flow with a y component: the ratio depends on the axis scale,
    so a ratio taken in normalized units (or with one shared factor) differs."""
    tr = _scene()
    k = 1.5
    pred = tr["d_true_px"] + np.array([k, 0.0])
    s = _stats(tr, pred)
    d = tr["d_true_px"]
    mag = np.linalg.norm(d, axis=-1)
    m = tr["covis"] & (mag >= 0.5)
    want = np.median((pred * d).sum(-1)[m] / mag[m] ** 2)
    assert s["shrink"] == pytest.approx(want, abs=1e-4)
    half = np.array([W / 2.0, H / 2.0])
    dn, pn = d / half, pred / half
    wrong = np.median((pn * dn).sum(-1)[m] / (dn * dn).sum(-1)[m])
    assert abs(want - wrong) > 1e-3


def test_holicity_principal_point_shift_matters_under_rotation():
    """A roll about the optical axis plus a move: the flow depends on (x - cx), so the
    +0.5 px shift into the W/2 convention is what makes the native-grid truth equal F1's
    u - p; the unshifted K is off by about half a pixel times the roll."""
    gtwarp = fid.load_gtwarp()
    h, w = 24, 32
    depth = np.full((h, w), 10.0, dtype=np.float32)
    k = np.array([[20.0, 0, w / 2], [0, 20.0, h / 2], [0, 0, 1]])
    rt = np.concatenate([np.eye(3), np.zeros((3, 1))], 1)
    a = 0.05
    rz = np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]])
    rt_b = np.concatenate([rz, np.array([[0.2], [-0.1], [0.0]])], 1)
    corr = fid.rendered_correspondence(gtwarp, depth, k, rt, rt_b)
    tr = E.holicity_truth(corr, depth, k, rt, rt_b, (h, w))
    yy, xx = np.mgrid[0:h, 0:w]
    v = tr["covis"]
    assert v.sum() > 0.5 * h * w
    want = np.stack((corr["u"] - xx, corr["v"] - yy), axis=-1)
    # 1e-6, not 1e-9: the grid centres are float32-rounded positions (as covis_strata builds
    # them), which the roll's flow gradient turns into about 1e-8 px
    assert np.abs(tr["d_true_px"][v] - want[v]).max() < 1e-6
    t = E._rt4(rt_b) @ np.linalg.inv(E._rt4(rt))
    pr = V._project(depth.astype(np.float64), depth.astype(np.float64), t, k, k, (h, w),
                    "nearest", "exact")  # fmt: skip
    pts = E.grid_centres(h, w)
    unshifted = np.stack(
        (pr["u"].numpy().reshape(h, w) - w * (pts[..., 0] + 1) / 2,
         pr["v"].numpy().reshape(h, w) - h * (pts[..., 1] + 1) / 2), axis=-1
    )  # fmt: skip
    assert np.abs(unshifted[v] - want[v]).max() > 1e-2


def test_paired_comparison_refuses_another_grid_and_checks_n_covis():
    ids = [f"p{i:03d}" for i in range(10)]
    ref = _frame({"epe_med": np.ones(10), "n_covis": np.full(10, 100)}, ids)
    oth = _frame({"epe_med": np.ones(10), "n_covis": np.full(10, 100)}, ids)
    ref["grid"], oth["grid"] = 640, 560
    with pytest.raises(ValueError, match="different model grids"):
        E.paired_table(ref, oth, ("epe_med",))
    assert len(E.paired_table(ref, oth, ("epe_med",), allow_cross_grid=True))
    oth["grid"] = 640
    oth.loc["p004", "n_covis"] = 99  # same median flow, other covisible set
    with pytest.raises(ValueError, match="ground truth"):
        E.paired_table(ref, oth, ("epe_med",))


def _write_tag(out, tag, df, meta):
    df.to_csv(out / f"epe_{tag}.csv")
    (out / f"epe_{tag}.meta.json").write_text(json.dumps(meta), encoding="utf-8")


def _scores(n, epe, grid):
    ids = [f"p{i:03d}" for i in range(n)]
    vals = {s: np.full(n, 0.5) for s in E.REPORT_STATS}
    vals["epe_med"] = epe + 0.01 * np.arange(n)
    df = _frame(vals, ids, band="gt20")
    df["n_covis"], df["grid"] = 100, grid
    return df


def test_compare_flags_v2_tags_only_and_refuses_partial_runs(tmp_path):
    base = {"pair_list_sha256": "abc", "gt_version": E.GT_VERSION}
    _write_tag(tmp_path, "ref", _scores(40, 1.0, 640), dict(_meta(), **base))
    v2 = dict(_meta(kind="finetune", weights_sha256="a" * 64, model_kind="ema"), **base)
    _write_tag(tmp_path, "s3", _scores(40, 1.3, 640), v2)
    _write_tag(tmp_path, "r3", _scores(40, 1.3, 560), dict(kind="v1", res=560, **base))
    flags = E.compare(tmp_path, "ref", ["s3", "r3"], expected={"hypersim": 40})
    assert [(f["tag"], f["stat"]) for f in flags] == [("s3", "epe_med")]
    t = pd.read_csv(tmp_path / "epe_paired_ref.csv")
    assert set(t[t.tag == "r3"].reading) == {"context, no flag rule"}
    with pytest.raises(SystemExit, match="incomplete"):
        E.compare(tmp_path, "ref", ["s3"], expected={"hypersim": 41})
    _write_tag(tmp_path, "s4", _scores(39, 1.3, 640), v2)
    with pytest.raises(SystemExit, match="pair sets differ"):
        E.compare(tmp_path, "ref", ["s4"], expected={"hypersim": 40})
    assert len(E.compare(tmp_path, "ref", ["s4"], {"hypersim": 40}, allow_partial=True)) == 1


def test_pair_list_hash_ignores_line_endings_and_layout(tmp_path):
    doc = {"b": [1, 2], "a": {"x": 0.5}}
    one = tmp_path / "one.json"
    two = tmp_path / "two.json"
    one.write_bytes(json.dumps(doc, indent=1).replace("\n", "\r\n").encode())
    two.write_bytes(json.dumps(doc).encode())
    h1 = E.content_sha256(json.loads(one.read_bytes()))
    assert h1 == E.content_sha256(json.loads(two.read_bytes()))
    assert h1 != E.content_sha256({"b": [2, 1], "a": {"x": 0.5}})


# least-squares scale
def _rounded_case(kind: str):
    """A synthetic flow field (400 x 500 px grid), its integer-rounded rendering, all
    covisible. 'spread': both components 0.3 to 5 px with random signs; 'rung2' and
    'rung05': a lateral flow of 2 or 0.5 px with 10 % jitter."""
    rng = np.random.default_rng(7)
    shape = (400, 500)
    if kind == "spread":
        d = rng.uniform(0.3, 5.0, (*shape, 2)) * rng.choice([-1.0, 1.0], (*shape, 2))
    else:
        mu = {"rung2": 2.0, "rung05": 0.5}[kind]
        d = np.zeros((*shape, 2))
        d[..., 0] = mu + 0.1 * mu * rng.standard_normal(shape)
    return d, np.rint(d), np.ones(shape, bool), np.ones(shape)


@pytest.mark.parametrize("kind", ["spread", "rung2"])
def test_ls_scale_is_one_for_splat_tracking_and_smooth_models_and_sees_shrinkage(kind):
    d, rend, covis, cert = _rounded_case(kind)
    for model in (rend, d):  # tracks the rendered splat / smooth geometry
        assert E.epe_stats(model, d, covis, cert)["shrink_ls"] == pytest.approx(1.0, abs=0.02)
        assert E.epe_stats(model, rend, covis, cert)["shrink_ls"] == pytest.approx(1.0, abs=0.02)
    s = E.epe_stats(0.8 * d, d, covis, cert)
    assert s["shrink_ls"] == pytest.approx(0.8, abs=1e-9)
    assert s["shrink_ls_all"] == pytest.approx(0.8, abs=1e-9)
    assert s["shrink_ls_inlier"] == 1.0


def test_ls_scale_near_the_half_pixel_rung_documents_the_threshold_bias():
    """Pins what the readout does at the 0.5 px rung (reported 2026-11-14): the |d| >= 0.5
    threshold selects the pixels that rounded up, so a splat-tracking model reads about 1.85
    against the continuous GT; without it about 1.07. Against the rendered GT a smooth
    model reads about 0.54 either way. Shrinkage by 0.8 still reads 0.8 against continuous."""
    d, rend, covis, cert = _rounded_case("rung05")
    track = E.epe_stats(rend, d, covis, cert)
    assert track["shrink_ls"] > 1.6
    assert track["shrink_ls_all"] == pytest.approx(1.07, abs=0.03)
    smooth_vs_rend = E.epe_stats(d, rend, covis, cert)
    assert smooth_vs_rend["shrink_ls"] == pytest.approx(0.54, abs=0.03)
    assert smooth_vs_rend["shrink_ls_all"] == pytest.approx(0.54, abs=0.03)
    assert E.epe_stats(0.8 * d, d, covis, cert)["shrink_ls"] == pytest.approx(0.8, abs=1e-9)


def test_ls_scale_ignores_outliers_beyond_8_px_and_reports_the_inlier_share():
    d, _, covis, cert = _rounded_case("spread")
    pred = 0.9 * d
    bad = np.zeros(covis.shape, bool)
    bad[::10] = True  # 10 % of the rows
    pred_out = pred.copy()
    pred_out[bad] += 50.0
    clean = E.epe_stats(pred, d, covis, cert)
    noisy = E.epe_stats(pred_out, d, covis, cert)
    assert noisy["shrink_ls"] == pytest.approx(0.9, abs=1e-9)
    assert noisy["shrink_ls_all"] == pytest.approx(0.9, abs=1e-9)
    assert clean["shrink_ls_inlier"] == 1.0
    assert noisy["shrink_ls_all_inlier"] == pytest.approx(0.9, abs=1e-9)
    mag = np.linalg.norm(d, axis=-1)
    sel = mag >= 0.5
    assert noisy["shrink_ls_inlier"] == pytest.approx((sel & ~bad).sum() / sel.sum())


# reading choice (criterion)
def _ref_holicity(values: dict, rungs=(0.5, 1.0, 2.0, 3.0, 5.0), pairs_per_rung=2):
    """Reference rows: values[col] maps a rung to the per-pair value (all pairs equal)."""
    rows = []
    for t in rungs:
        for j in range(pairs_per_rung):
            r = {"pair_id": f"h{t:g}_{j}", "population": "holicity", "flow_target": t,
                 "band": E.band_of(t)}  # fmt: skip
            for col, f in values.items():
                r[col] = f(t)
            rows.append(r)
    rows.append({"pair_id": "hs0", "population": "hypersim", "flow_target": np.nan,
                 "band": "gt20", **{c: 5.0 for c in values}})  # fmt: skip
    return pd.DataFrame(rows).set_index("pair_id")


def test_choose_reading_takes_the_statistic_closest_to_one_per_band():
    vals = {
        "shrink": lambda t: 1.3 if t < 3 else 1.01,
        "shrink_rend": lambda t: 1.02 if t < 3 else 1.05,
        "shrink_ls": lambda t: 1.1,
        "shrink_ls_rend": lambda t: 1.04,
        "shrink_ls_all": lambda t: 0.97,
        "shrink_ls_all_rend": lambda t: 0.9,
        "epe_med": lambda t: 0.4,
        "epe_med_rend": lambda t: 0.03,
    }
    res = E.choose_reading(_ref_holicity(vals))
    assert set(res) == {"lt3", "3to8"}  # the Hypersim row is not read
    assert res["lt3"]["shrink_statistic"] == "shrink_rend"
    assert res["lt3"]["score_median_abs_dev_from_1"]["shrink"] == pytest.approx(0.3)
    assert res["3to8"]["shrink_statistic"] == "shrink"
    assert res["lt3"]["rungs"] == ["0.5", "1", "2"] and res["lt3"]["pairs"] == 6
    assert res["lt3"]["epe_statistic"] == "epe_med_rend"
    assert "epe_statistic" not in res["3to8"]


def test_choose_reading_scores_the_median_over_rungs_of_per_rung_medians():
    # per rung: pairs (1.0, 1.4) -> rung median 1.2; rungs deviate 0.2, 0.2, 0.0 -> score 0.2
    rows = []
    for t, pv in ((0.5, (1.0, 1.4)), (1.0, (1.0, 1.4)), (2.0, (1.0, 1.0))):
        for j, v in enumerate(pv):
            rows.append({"pair_id": f"h{t}_{j}", "population": "holicity", "flow_target": t,
                         "band": "lt3", **{c: 2.0 for c in E.SHRINK_CANDIDATES},
                         "shrink": v, "epe_med": 0.1, "epe_med_rend": 0.1})  # fmt: skip
    res = E.choose_reading(pd.DataFrame(rows).set_index("pair_id"))
    assert res["lt3"]["per_rung_value"]["shrink"] == {"0.5": 1.2, "1": 1.2, "2": 1.0}
    assert res["lt3"]["score_median_abs_dev_from_1"]["shrink"] == pytest.approx(0.2)
    assert res["lt3"]["shrink_statistic"] == "shrink"
    assert res["lt3"]["epe_statistic"] == "epe_med"  # a tie keeps the continuous GT


def test_choose_reading_ties_go_to_ls_all_then_ls():
    same = {c: (lambda t: 1.05) for c in E.SHRINK_CANDIDATES}
    same.update(epe_med=lambda t: 0.4, epe_med_rend=lambda t: 0.5)
    assert E.choose_reading(_ref_holicity(same))["lt3"]["shrink_statistic"] == "shrink_ls_all"
    no_all = dict(same, shrink_ls_all=lambda t: 1.2)
    assert E.choose_reading(_ref_holicity(no_all))["lt3"]["shrink_statistic"] == "shrink_ls"
    res = E.choose_reading(_ref_holicity(no_all))
    assert res["lt3"]["epe_statistic"] == "epe_med"


# flag mapping (smoke outcome)
def test_flag_mapping_is_the_recorded_smoke_outcome():
    """The smoke run fixed the statistic for each population and band."""
    assert E.FLAG_READING == {
        ("holicity", "lt3"): ("epe_med_rend", "shrink_ls_rend"),
        ("holicity", "3to8"): ("epe_med", "shrink_ls_all"),
        ("holicity", "8to20"): ("epe_med", "shrink_ls_all"),
        ("holicity", "gt20"): ("epe_med", "shrink"),
        ("hypersim", "lt3"): ("epe_med", "shrink"),
        ("hypersim", "3to8"): ("epe_med", "shrink"),
        ("hypersim", "8to20"): ("epe_med", "shrink"),
        ("hypersim", "gt20"): ("epe_med", "shrink"),
    }
    assert E.flag_reading("scannetpp", "gt20") == ("epe_med", "shrink")


SMOKE_CHOICE = E.C.RUNS_ROOT / "geowarp" / "epe_smoke" / "epe_reading_choice.json"


@pytest.mark.skipif(not SMOKE_CHOICE.is_file(), reason="no smoke reading choice on this machine")
@pytest.mark.integration
def test_flag_mapping_equals_the_smoke_reading_choice():
    """Code and record cannot drift: the reference-only criterion's output (--choose-reading
    on the smoke) names the same statistics as FLAG_READING for every HoliCity band."""
    choice = json.loads(SMOKE_CHOICE.read_text(encoding="utf-8"))
    assert set(choice) == set(E.BANDS)
    for band, entry in choice.items():
        epe, shrink = E.FLAG_READING[("holicity", band)]
        assert shrink == entry["shrink_statistic"]
        assert epe == entry.get("epe_statistic", "epe_med")


def test_flag_rule_reads_the_mapped_statistic_per_population_and_band():
    rows = [
        # HoliCity < 3: the rendered-GT statistics are read, the continuous ones are not
        ("holicity", "lt3", "epe_med", 450, 0.1, 0.05, 0.2),
        ("holicity", "lt3", "shrink", 450, -0.1, -0.2, -0.05),
        ("holicity", "lt3", "epe_med_rend", 450, 0.01, 0.005, 0.02),  # flag
        ("holicity", "lt3", "shrink_ls_rend", 450, -0.01, -0.02, -0.001),  # flag
        # HoliCity [3, 8): epe_med and shrink_ls_all
        ("holicity", "3to8", "shrink", 300, -0.1, -0.2, -0.05),
        ("holicity", "3to8", "shrink_ls_all", 300, -0.01, -0.02, -0.001),  # flag
        ("holicity", "3to8", "epe_med", 300, 0.01, 0.005, 0.02),  # flag
        # HoliCity > 20: epe_med and shrink (the median ratio)
        ("holicity", "gt20", "shrink_ls_all", 534, -0.01, -0.02, -0.001),
        ("holicity", "gt20", "shrink", 534, -0.01, -0.02, -0.001),  # flag
        # Hypersim: epe_med and shrink
        ("hypersim", "gt20", "shrink_ls_all", 300, -0.01, -0.02, -0.001),
        ("hypersim", "gt20", "epe_med_rend", 300, 0.01, 0.005, 0.02),
        ("hypersim", "gt20", "epe_med", 300, 0.01, 0.005, 0.02),  # flag
    ]
    got = [(f["population"], f["band"], f["stat"]) for f in E.flag_rule(_table(rows))]
    assert got == [
        ("holicity", "lt3", "epe_med_rend"),
        ("holicity", "lt3", "shrink_ls_rend"),
        ("holicity", "3to8", "shrink_ls_all"),
        ("holicity", "3to8", "epe_med"),
        ("holicity", "gt20", "shrink"),
        ("hypersim", "gt20", "epe_med"),
    ]


def test_compare_resolves_a_checkpoint_path_to_its_tag(tmp_path):
    from gconbench.scorer import maps as M  # noqa: N812

    sys.path.insert(0, str(REPO / "scripts" / "training"))
    import geowarp_v2_lib as lib

    ck = tmp_path / "ckpt_step006000.pt"
    torch.save(
        {
            "model": {"a.weight": torch.ones(2, 2)},
            "model_kind": "ema",
            "steps": 6000,
            "run_id": "geowarp_v2_def_s3",
            "base": lib.BASE_TAG,
            "base_sha256": lib.ROMAV2_SHA256,
        },
        ck,
    )
    infos, matchers = dict(M.V2_INFO), dict(M.MATCHERS)
    try:
        tag = E.resolve_tag(str(ck))
        assert tag.startswith("romav2_201_ft_geowarp_v2_def_s3_s006000_") and tag.endswith("_r640")
        assert E.resolve_tag("r3_s2000_v1_560") == "r3_s2000_v1_560"
    finally:
        M.V2_INFO.clear()
        M.V2_INFO.update(infos)
        M.MATCHERS.clear()
        M.MATCHERS.update(matchers)


# ScanNet++ exam
def _spp_scene(tx=0.2, ty=-0.1, tz=0.3):
    """Non-square synthetic: a plane with a NaN hole (no mesh), K in the W/2 convention."""
    depth_a = _plane()
    depth_a[5:13, 11:29] = np.nan  # a window: no surface (edges off nearest-pixel ties)
    depth_b = _plane(Z0 - tz)
    return depth_a, depth_b, _move(tx=tx, ty=ty, tz=tz)


def test_scannetpp_truth_identity_is_zero_and_holes_are_not_covisible():
    depth_a, _, _ = _spp_scene()
    tr = E.scannetpp_truth(depth_a, depth_a, np.eye(4), K, G)
    hole = np.isnan(depth_a).reshape(-1)[E.nearest_index((H, W), G).reshape(-1)].reshape(G)
    assert hole.any()
    assert np.array_equal(tr["covis"], ~hole)
    assert np.abs(tr["d_true_px"][tr["covis"]]).max() < 1e-4
    s = E.epe_stats(np.zeros((*G, 2)), tr["d_true_px"], tr["covis"], np.ones(G))
    assert s["epe_med"] == pytest.approx(0.0, abs=1e-4)


@pytest.mark.parametrize("k", [0.5, 3.0])
def test_scannetpp_truth_shifted_label_gives_k(k):
    depth_a, depth_b, t = _spp_scene()
    tr = E.scannetpp_truth(depth_a, depth_b, t, K, G)
    assert tr["covis"].mean() > 0.5
    sx = _stats(tr, tr["d_true_px"] + np.array([k, 0.0]))
    sy = _stats(tr, tr["d_true_px"] + np.array([0.0, k]))
    assert sx["epe_med"] == pytest.approx(k, abs=2e-4)
    assert sy["epe_med"] == pytest.approx(k, abs=2e-4)
    # same projection as the Hypersim path once the holes are zero depth
    hs = E.hypersim_truth(np.nan_to_num(depth_a), depth_b, t, K, G)
    assert np.array_equal(hs["covis"], tr["covis"])
    assert np.array_equal(hs["d_true_px"], tr["d_true_px"])


def test_scannetpp_truth_drops_anonymised_pixels_of_a_and_of_b_at_the_landing():
    depth_a, _, _ = _spp_scene(tx=0.0, ty=0.0, tz=0.0)  # identity motion
    depth_b = depth_a.copy()
    plain = E.scannetpp_truth(depth_a, depth_b, np.eye(4), K, G)
    mask_a = np.ones((H, W), bool)
    mask_a[30:40, 0:20] = False
    mask_b = np.ones((H, W), bool)
    mask_b[41:51, 61:89] = False  # edges off the nearest-pixel ties of this grid
    tr = E.scannetpp_truth(depth_a, depth_b, np.eye(4), K, G, mask_a=mask_a, mask_b=mask_b)
    idx = E.nearest_index((H, W), G)
    ok_a = mask_a.reshape(-1)[idx]
    ok_b = mask_b.reshape(-1)[idx]  # identity: the landing is the same pixel
    assert np.array_equal(tr["covis"], plain["covis"] & ok_a & ok_b)
    assert (~ok_a).any() and (~ok_b).any()


def test_scannetpp_population_refuses_another_manifest(tmp_path):
    other = tmp_path / "manifest.jsonl"
    other.write_text('{"pair_id": "x"}\n', encoding="utf-8")
    with pytest.raises(SystemExit, match="sha256"):
        E.ScanNetPPPopulation(other)


_SPP_OK = (
    E.SCANNETPP_EXAM_MANIFEST.is_file()
    and (
        E.C.DATA_ROOT / "scannetpp" / "data" / "3f15a9266d" / "scans" / "mesh_aligned_0.05.ply"
    ).is_file()
)
_SCREEN = E.C.RUNS_ROOT / "scannetpp_qc" / "scannetpp_exam_qc_pairs.csv"
SPP_PAIR = "06f4a87280144916"  # 3f15a9266d DSC06711 -> DSC06712, rung 40, 825 SIFT inliers


@pytest.fixture(scope="module")
def spp_pop():
    pytest.importorskip("open3d")
    if not _SPP_OK:
        pytest.skip("ScanNet++ exam manifest or scene 3f15a9266d not on this machine")
    return E.ScanNetPPPopulation()


@pytest.mark.integration
def test_scannetpp_population_holds_the_exam_negatives(spp_pop):
    assert len(spp_pop.rows) == 439
    assert {float(r["provenance"]["flow_target"]) for r in spp_pop.rows} == {
        20.0, 40.0, 80.0, 160.0, 320.0}  # fmt: skip
    assert {r["provenance"]["slice"] for r in spp_pop.rows} == {"exam"}


@pytest.mark.integration
def test_scannetpp_real_identity_anchor_is_exactly_zero(spp_pop):
    rows = [
        json.loads(x)
        for x in E.SCANNETPP_EXAM_MANIFEST.read_text(encoding="utf-8").splitlines()
        if x
    ]
    anchor = next(r for r in rows if r["provenance"]["scene"] == "3f15a9266d"
                  and r["provenance"]["frame_a"] == r["provenance"]["frame_b"])  # fmt: skip
    da, db, t, k, ma, mb = spp_pop.geometry(anchor)
    assert np.array_equal(t, np.eye(4))
    tr = E.scannetpp_truth(da, db, t, k, (640, 640), ma, mb)
    assert tr["covis"].mean() > 0.5
    assert np.abs(tr["d_true_px"][tr["covis"]]).max() < 1e-3


@pytest.mark.integration
def test_scannetpp_real_pair_agrees_with_the_screens_label_and_sift(spp_pop):
    """Exam pair 06f4a87280144916: (1) on its native grid, the GT landing equals the SIFT
    screen's own per-point label (scripts/scannetpp_sift_epe.label_landing, exact ray per
    point) at covisible pixel centres; (2) the SIFT inliers' end-point median against this
    GT equals the screen's recorded value for the pair and is close to its scene median."""
    pytest.importorskip("cv2")
    import scannetpp_sift_epe as S  # noqa: N812

    row = next(r for r in spp_pop.rows if r["pair_id"] == SPP_PAIR)
    da, db, t, k, ma, mb = spp_pop.geometry(row)
    h, w = da.shape
    tr = E.scannetpp_truth(da, db, t, k, (h, w), ma, mb)
    covis, d = tr["covis"], tr["d_true_px"]
    scene = spp_pop.scene(row["provenance"]["scene"])
    fa = scene["frames"][row["provenance"]["frame_a"]]
    fb = scene["frames"][row["provenance"]["frame_b"]]
    mesh = scene["mesh"]

    rng = np.random.default_rng(0)
    jj, ii = np.nonzero(covis)
    pick = rng.choice(len(ii), 3000, replace=False)
    pts = np.stack([ii[pick], jj[pick]], -1).astype(np.float64)  # OpenCV: centre at integers
    lab = S.label_landing(mesh, k, fa.t_wc, fb.t_wc, pts, w, h)
    ok = np.isfinite(lab).all(1)
    assert ok.mean() > 0.95
    mine = pts + d[jj[pick], ii[pick]]
    diff = np.linalg.norm(mine[ok] - lab[ok], axis=1)
    assert np.median(diff) < 0.05

    from PIL import Image

    ia = np.asarray(Image.open(fa.image).convert("RGB"))
    ib = np.asarray(Image.open(fb.image).convert("RGB"))
    pa, pb = S.sift_inliers(ia, ib)
    ci = np.clip(np.rint(pa[:, 0]).astype(int), 0, w - 1)
    cj = np.clip(np.rint(pa[:, 1]).astype(int), 0, h - 1)
    use = covis[cj, ci] & S._valid_at(ma, pa) & S._valid_at(mb, pb)
    assert use.sum() >= S.MIN_USED
    epe = np.linalg.norm(pa[use] + d[cj[use], ci[use]] - pb[use], axis=1)
    import pandas as pd

    if not _SCREEN.is_file():
        pytest.skip("SIFT screen output not on this machine")
    screen = pd.read_csv(_SCREEN, dtype={"pair_id": str}).set_index("pair_id")
    scene_med = json.loads(_SCREEN.with_name("scannetpp_exam_qc_scenes.json").read_text("utf-8"))[
        "scenes"]["3f15a9266d"]["median_epe_px"]  # fmt: skip
    assert np.median(epe) == pytest.approx(screen.loc[SPP_PAIR, "epe_median"], abs=0.1)
    assert abs(np.median(epe) - scene_med) < 0.25
    assert np.median(epe) < S.GATE_PX


@pytest.mark.integration
def test_scannetpp_band_is_read_at_640_whatever_the_model_grid(spp_pop):
    row = next(r for r in spp_pop.rows if r["pair_id"] == SPP_PAIR)
    job = next(j for j in spp_pop.jobs() if j.pair_id == SPP_PAIR)
    t640, t560 = job.truth((640, 640)), job.truth((560, 560))
    assert t640["band"] == t560["band"] == E.band_of(
        E.epe_stats(t640["d_true_px"], t640["d_true_px"], t640["covis"], np.ones((640, 640)))[
            "true_med_px"])  # fmt: skip
    assert float(row["provenance"]["flow_target"]) == 40.0 and t640["band"] == "gt20"


# ScanNet++: additional cases
def test_scannetpp_b_mask_is_read_at_the_landing_not_at_a_pixel():
    """Pure sideways move by 12 px: B's anonymised block covers where A's centres LAND, not
    where they sit. Reading B's mask at A's pixel would drop other centres."""
    shift_px = 12.0
    t = _move(tx=shift_px * Z0 / F_PX)  # every A pixel lands 12 px to the left in B
    plain = E.scannetpp_truth(_plane(), _plane(), t, K, G)
    mask_b = np.ones((H, W), bool)
    mask_b[:, 41:61] = False  # B columns 41..60
    tr = E.scannetpp_truth(_plane(), _plane(), t, K, G, mask_b=mask_b)
    x_a = W * (E.grid_centres(*G)[..., 0] + 1) / 2  # A's centres in native px
    x_land = x_a - shift_px
    in_block = (np.floor(x_land) >= 41) & (np.floor(x_land) <= 60)
    assert in_block.any()
    assert np.array_equal(tr["covis"], plain["covis"] & ~in_block)
    at_a_pixel = (np.floor(x_a) >= 41) & (np.floor(x_a) <= 60)
    assert not np.array_equal(tr["covis"], plain["covis"] & ~at_a_pixel)


def test_scannetpp_band_is_computed_on_the_640_grid(monkeypatch):
    """The band reads the 640-grid truth even when the model grid is 560, and never the rung:
    a stand-in truth gives 15 px of flow at 640 and 25 px elsewhere, on a rung-40 row."""
    pop = object.__new__(E.ScanNetPPPopulation)
    pop.rows = [{"pair_id": "p", "provenance": {"scene": "s", "frame_a": "a", "frame_b": "b",
                                                "flow_target": "40.0"}}]  # fmt: skip
    pop.geometry = lambda row: (None, None, None, None, None, None)
    calls = []

    def fake_truth(da, db, t, k, grid, mask_a=None, mask_b=None):
        calls.append(tuple(grid))
        mag = 15.0 if tuple(grid) == E.REF_GRID else 25.0
        d = np.zeros((*grid, 2))
        d[..., 0] = mag
        return {"d_true_px": d, "covis": np.ones(grid, bool), "w": 1752, "h": 1168}

    monkeypatch.setattr(E, "scannetpp_truth", fake_truth)
    job = next(pop.jobs())
    assert job.truth((560, 560))["band"] == "8to20"
    assert calls == [(560, 560), E.REF_GRID]
    assert job.truth(E.REF_GRID)["band"] == "8to20"


def test_compare_refuses_a_population_it_cannot_size_and_a_population_mismatch(tmp_path):
    base = {"pair_list_sha256": "abc", "gt_version": E.GT_VERSION,
            "populations": ["hypersim", "scannetpp"], "scannetpp_manifest_sha256": "f00"}  # fmt: skip
    _write_tag(tmp_path, "ref", _scores(40, 1.0, 640), dict(_meta(), **base))
    v2 = dict(_meta(kind="finetune", weights_sha256="a" * 64, model_kind="ema"), **base)
    _write_tag(tmp_path, "s3", _scores(40, 1.3, 640), v2)
    with pytest.raises(SystemExit, match=r"cannot check.*scannetpp"):
        E.compare(tmp_path, "ref", ["s3"], expected={"hypersim": 40})
    _write_tag(tmp_path, "s4", _scores(40, 1.3, 640), dict(v2, populations=["hypersim"]))
    with pytest.raises(SystemExit, match="populations"):
        E.compare(tmp_path, "ref", ["s4"], expected={"hypersim": 40, "scannetpp": 0},
                  allow_partial=True)  # fmt: skip
    _write_tag(tmp_path, "s5", _scores(40, 1.3, 640), dict(v2, scannetpp_manifest_sha256="bad"))
    with pytest.raises(SystemExit, match="scannetpp_manifest_sha256"):
        E.compare(tmp_path, "ref", ["s5"], expected={"hypersim": 40, "scannetpp": 0},
                  allow_partial=True)  # fmt: skip


# cluster bootstrap (amendment 2026-11-16)
def test_cluster_draw_resamples_whole_clusters():
    groups = [np.array([0, 1, 2]), np.array([3, 4, 5, 6, 7]), np.array([8, 9])]
    rng = np.random.default_rng(0)
    for _ in range(200):
        idx = E._cluster_index_draw(groups, rng)
        counts = [np.isin(idx, g).sum() for g in groups]
        assert all(c % len(g) == 0 for c, g in zip(counts, groups, strict=True))
        assert sum(c // len(g) for c, g in zip(counts, groups, strict=True)) == len(groups)
        for g in groups:  # a drawn cluster brings all its pairs, never a subset
            hit = np.isin(g, idx)
            assert hit.all() or not hit.any()


def _clustered(n_clusters=20, per=20, seed=3):
    """Per-pair deltas = shared cluster effect (sd 0.1) + small pair noise (sd 0.01)."""
    rng = np.random.default_rng(seed)
    eff = rng.normal(0.05, 0.1, n_clusters)
    cl = np.repeat(np.arange(n_clusters), per)
    a = rng.uniform(0.5, 1.5, n_clusters * per)
    b = a + eff[cl] + rng.normal(0, 0.01, n_clusters * per)
    return a, b, np.array([f"c{c}" for c in cl])


def test_cluster_bootstrap_is_wider_than_the_pair_bootstrap_on_correlated_clusters():
    a, b, cl = _clustered()
    d, lo, hi, n_cl = E.cluster_paired_delta(a, b, cl)
    ids = [f"p{i}" for i in range(len(a))]
    import geowarp_select as S  # noqa: N812

    _, plo, phi, _ = S.paired_delta(
        pd.DataFrame({"x": a}, index=ids), pd.DataFrame({"x": b}, index=ids),
        np.ones(len(a), bool), np.median, np.random.default_rng(0), "x")  # fmt: skip
    assert n_cl == 20
    assert d == pytest.approx(np.median(b) - np.median(a))
    assert (hi - lo) > 2.0 * (phi - plo)
    assert E.cluster_paired_delta(a, b, cl) == (d, lo, hi, n_cl)  # fresh rng(0): reproducible


def test_cluster_bootstrap_with_one_cluster_has_no_ci():
    d, lo, hi, n_cl = E.cluster_paired_delta(np.ones(10), np.ones(10) * 2, np.array(["c"] * 10))
    assert d == pytest.approx(1.0) and n_cl == 1 and np.isnan(lo) and np.isnan(hi)


def test_paired_table_carries_cluster_cis_for_the_flag_and_pair_cis_as_information():
    a, b, cl = _clustered()
    ids = [f"p{i:03d}" for i in range(len(a))]
    ref = _frame({"epe_med": a}, ids)
    oth = _frame({"epe_med": b}, ids)
    ref["scene"] = oth["scene"] = cl
    row = E.paired_table(ref, oth, ("epe_med",)).query("band == '3to8'").iloc[0]
    assert row.n_clusters == 20
    lo, hi = E.cluster_paired_delta(a, b, cl)[1:3]
    assert (row.lo, row.hi) == (lo, hi)
    assert (row.hi - row.lo) > 2.0 * (row.hi_pair - row.lo_pair)
    flags = E.flag_rule(pd.DataFrame([{**row.to_dict(), "lo": 0.01, "lo_pair": -1.0}]))
    assert len(flags) == 1  # the flag reads lo/hi (cluster), not the pair CI


def test_paired_table_needs_the_cluster_column():
    ids = [f"p{i:03d}" for i in range(10)]
    ref = _frame({"epe_med": np.ones(10)}, ids).drop(columns="scene")
    with pytest.raises(ValueError, match="scene"):
        E.paired_table(ref, ref.copy(), ("epe_med",))
