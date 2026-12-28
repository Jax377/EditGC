"""Fidelity gates F1 and F2 of the rebuilt RoMa v2 objective
(scripts/geowarp_v2_fidelity.py): the statistics and the HoliCity ground-truth
reconstruction on synthetic inputs, the F1 per-refiner report and output pinning, F2's
recipe path and its schedule extension, and F2 end to end on CPU (GPU hidden with -1)
with a tiny stand-in model and stand-in cells. CPU only, no romav2 model, no data.
"""

# ruff: noqa: N803, N806  (H, W, P, K, G: geometry names)
from __future__ import annotations

import json
import math
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn.functional as F  # noqa: N812

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "scripts"))

import geowarp_v2_fidelity as fid  # noqa: E402


# F2: the R statistic
def welford_r(G: torch.Tensor, split=(3, 5)) -> fid.GradWelford:
    """Feed G (N, D) as per-tensor lists (D split into tensors of the given sizes)."""
    sizes = [*split, G.shape[1] - sum(split)]
    acc = fid.GradWelford([(s,) for s in sizes], "cpu")
    for g in G:
        acc.update(list(torch.split(g, sizes)))
    return acc


def test_r_is_near_one_for_pure_noise_gradients():
    g = torch.Generator().manual_seed(0)
    G = torch.randn(200, 4000, generator=g)
    r = welford_r(G).r()
    assert 0.9 < r < 1.1
    assert r == pytest.approx(fid.r_statistic_direct(G), rel=1e-6)


def test_r_is_large_for_a_constant_bias():
    g = torch.Generator().manual_seed(1)
    bias = torch.randn(4000, generator=g)
    G = bias + 0.5 * torch.randn(200, 4000, generator=g)
    r = welford_r(G).r()
    assert r > 20
    assert r == pytest.approx(fid.r_statistic_direct(G), rel=1e-6)


def test_none_gradients_count_as_zero_including_before_the_first_real_one():
    g = torch.Generator().manual_seed(2)
    G = torch.randn(30, 12, generator=g)
    G[:4] = 0  # the first four batches never reach this group
    G[10] = 0
    acc = fid.GradWelford([(5,), (7,)], "cpu")
    for i, row in enumerate(G):
        acc.update([None, None] if i < 4 or i == 10 else list(torch.split(row, (5, 7))))
    assert acc.n == 30
    assert acc.r() == pytest.approx(fid.r_statistic_direct(G), rel=1e-6)


def test_r_survives_a_state_round_trip():
    g = torch.Generator().manual_seed(3)
    G = torch.randn(50, 9, generator=g) + 0.3
    a = fid.GradWelford([(9,)], "cpu")
    for row in G[:20]:
        a.update([row])
    b = fid.GradWelford([(9,)], "cpu")
    b.load_state_dict(a.state_dict())
    for row in G[20:]:
        b.update([row])
    assert b.r() == pytest.approx(fid.r_statistic_direct(G), rel=1e-6)
    with pytest.raises(RuntimeError, match="shapes"):
        fid.GradWelford([(8,)], "cpu").load_state_dict(a.state_dict())


def test_ratio_verdict():
    assert fid.r_ratio_verdict(10.0, 5.0) and not fid.r_ratio_verdict(10.0, 5.01)
    assert not fid.r_ratio_verdict(10.0, float("nan"))


def test_schedule_interleaves_the_cells_and_resume_counts_match():
    sched = fid.f2_schedule(100)
    assert len(sched) == 200
    assert [c for _, c, _ in sched[:4]] == ["replay_megadepth", "replay_bmvs"] * 2
    for cell in fid.F2_CELLS:
        assert [j for _, c, j in sched if c == cell] == list(range(100))
    assert len(fid.f2_schedule(100, limit=3)) == 3
    for n_done in range(0, 12):
        want = {c: sum(1 for k, cc, _ in sched[:n_done] if cc == c) for c in fid.F2_CELLS}
        assert fid.cell_batches_done(n_done) == want


# F1: the d2 statistics
def calibrated_field(n: int, seed: int, scale_p: float = 1.0, iso: bool = False):
    """Per pixel a random PD covariance S (std 0.2 to 1.5 px, isotropic with iso),
    r ~ N(0, S), P = S^-1 (times scale_p): what a calibrated model would output."""
    rng = np.random.default_rng(seed)
    ang = rng.uniform(0, np.pi, n)
    s1 = rng.uniform(0.2, 1.5, n)
    s2 = s1 if iso else rng.uniform(0.2, 1.5, n)
    c, s = np.cos(ang), np.sin(ang)
    Rm = np.stack([np.stack([c, -s], -1), np.stack([s, c], -1)], -2)
    S = Rm @ (np.eye(2) * np.stack([s1**2, s2**2], -1)[:, None, :]) @ np.swapaxes(Rm, -1, -2)
    L = np.linalg.cholesky(S)
    r = (L @ rng.standard_normal((n, 2, 1)))[..., 0]
    P = np.linalg.inv(S) * scale_p
    prec = np.stack([P[:, 0, 0], P[:, 1, 0], P[:, 1, 1]], -1)
    return r, prec


def run_d2(r_px, prec, scale=(320.0, 320.0)):
    n = len(r_px)
    pred = (r_px / np.asarray(scale))[None]  # normalised; GT at 0
    out = fid.pair_d2(pred, prec[None], np.zeros((1, n, 2)), np.ones((1, n), bool), scale)
    s = fid.D2Stats()
    s.add(out["d2"], out["sigma"], out["r2"])
    return s.summary(), out


def test_calibrated_gaussian_gives_the_chi2_2_median_and_passes():
    r, prec = calibrated_field(200_000, 0)
    summ, out = run_d2(r, prec)
    assert out["n_gate"] == pytest.approx(200_000, rel=1e-3)  # 8 px truncation negligible
    assert summ["median_d2_estimate"] == pytest.approx(2 * math.log(2), rel=0.03)
    assert summ["frac_d2_le_2.30"] == pytest.approx(0.683, abs=0.005)
    assert summ["frac_d2_le_5.99"] == pytest.approx(0.95, abs=0.005)
    assert summ["mean_d2"] == pytest.approx(2.0, rel=0.02)
    assert summ["gate_pass"]


def test_reliability_bins_track_the_predicted_std_for_isotropic_errors():
    """det(P)^(-1/4) is the geometric mean of the two stds and RMS |r| / sqrt 2 their
    quadratic mean: equal for isotropic errors (the V3 curve's reading)."""
    r, prec = calibrated_field(200_000, 6, iso=True)
    summ, _ = run_d2(r, prec)
    filled = [b for b in summ["reliability"] if b["n"] > 5000]
    assert len(filled) >= 4
    for b in filled:
        assert b["rms_r_over_sqrt2_px"] == pytest.approx(b["mean_pred_sigma_px"], rel=0.05)


@pytest.mark.parametrize("scale_p", [10.0, 0.1])
def test_overconfident_or_underconfident_precision_fails(scale_p):
    r, prec = calibrated_field(50_000, 1, scale_p=scale_p)
    summ, _ = run_d2(r, prec)
    assert summ["median_d2_estimate"] == pytest.approx(2 * math.log(2) * scale_p, rel=0.05)
    assert not summ["gate_pass"]


@pytest.mark.parametrize(
    "values, passed",
    [
        ([0.5, 0.5, 1.0], False),  # 2nd smallest 0.5 < 0.69
        ([0.5, 0.69, 1.0], True),  # 2nd smallest exactly 0.69
        ([0.5, 0.6, 3.0, 3.0], False),  # ceil(4 / 2) = 2nd smallest = 0.6
        ([0.5, 2.77, 3.0, 3.0], True),  # 2nd smallest exactly 2.77
        ([2.8, 3.0, 0.1], False),
    ],
)
def test_gate_uses_the_exact_ceil_half_order_statistic(values, passed):
    s = fid.D2Stats()
    v = np.asarray(values)
    s.add(v, np.ones_like(v), np.ones_like(v))
    assert s.summary()["gate_pass"] is passed


def test_d2_stats_record_round_trip_and_merge():
    rng = np.random.default_rng(4)
    a, b = rng.chisquare(2, 1000), rng.chisquare(2, 500)
    a[0] = 0.0  # underflow bin
    sa, sb, sall = fid.D2Stats(), fid.D2Stats(), fid.D2Stats()
    sa.add(a, np.full(a.shape, 0.4), a)
    sb.add(b, np.full(b.shape, 2.5), b)
    sall.add(np.r_[a, b], np.r_[np.full(a.shape, 0.4), np.full(b.shape, 2.5)], np.r_[a, b])
    back = fid.D2Stats.from_record(json_round_trip(sa.to_record()))
    back.merge(sb)
    assert back.summary() == sall.summary()


def json_round_trip(x):
    import json

    return json.loads(json.dumps(x))


def test_pair_d2_applies_the_8px_mask_and_drops_singular_p():
    scale = (16.0, 16.0)
    r_px = np.array([[7.9, 0.0], [0.0, 8.0], [3.0, 4.0], [1.0, 1.0]])
    prec = np.array([[1.0, 0.0, 1.0], [1.0, 0.0, 1.0], [1.0, 0.0, 1.0], [1.0, 1.0, 1.0]])
    out = fid.pair_d2(
        (r_px / 16.0)[None], prec[None], np.zeros((1, 4, 2)), np.ones((1, 4), bool), scale
    )
    assert out["n_gate"] == 3  # 8.0 px exactly is out (strict <)
    assert out["n_bad_det"] == 1  # det = 1 - 1 = 0
    assert np.allclose(np.sort(out["d2"]), [25.0, 7.9**2])


# F1: ground truth from the holicity_warp construction
@pytest.fixture(scope="module")
def gtwarp():
    return fid.load_gtwarp()


def plane_scene(h=24, w=32, z=10.0, sky_rows=0):
    depth = np.full((h, w), z, dtype=np.float32)
    if sky_rows:
        depth[:sky_rows] = np.nan
    K = np.array([[20.0, 0, w / 2], [0, 20.0, h / 2], [0, 0, 1]])
    Rt = np.concatenate([np.eye(3), np.zeros((3, 1))], 1)
    return depth, K, Rt


def test_identity_pose_maps_every_pixel_to_itself(gtwarp):
    depth, K, Rt = plane_scene(sky_rows=3)
    c = fid.rendered_correspondence(gtwarp, depth, K, Rt, Rt)
    yy, xx = np.mgrid[0:24, 0:32]
    v = c["valid"]
    assert not v[:3].any() and v[3:].all()  # sky has no counterpart
    assert np.array_equal(c["ui"][v], xx[v]) and np.array_equal(c["vi"][v], yy[v])


def test_lateral_dolly_rounds_to_the_rendered_pixel(gtwarp):
    """Plane at z = 10, fx = 20, camera moved by b along +x: every pixel moves by
    -fx b / z = -2.4 px; the splat writes it 2 px left (rint), the last two columns'
    targets... the first two columns leave the frame."""
    depth, K, Rt = plane_scene()
    rt_b = Rt.copy()
    rt_b[0, 3] = -1.2  # camera centre at +1.2 m: t = -R C
    c = fid.rendered_correspondence(gtwarp, depth, K, Rt, rt_b)
    _, xx = np.mgrid[0:24, 0:32]
    assert np.allclose(c["u"], xx - 2.4)
    v = c["valid"]
    assert not v[:, :2].any() and v[:, 2:].all()
    assert np.array_equal(c["ui"][v], (xx - 2)[v])


def test_writer_map_reproduces_forward_warp_including_collisions(gtwarp):
    """A ramp in depth plus a forward and sideways move: targets collide and leave
    holes. B rebuilt from the writer map equals gtwarp.forward_warp's image, so every
    valid A pixel is exactly the one B shows at its GT position."""
    rng = np.random.default_rng(5)
    h, w = 40, 48
    depth = (6 + 4 * np.linspace(0, 1, w)[None] + rng.uniform(0, 0.3, (h, w))).astype(np.float32)
    depth[:5, :7] = np.nan
    K = np.array([[30.0, 0, w / 2], [0, 30.0, h / 2], [0, 0, 1]])
    Rt = np.concatenate([np.eye(3), np.zeros((3, 1))], 1)
    rt_b = Rt.copy()
    rt_b[:, 3] = [-0.9, 0.2, 1.5]  # camera moves back: the image shrinks, targets collide
    rgb = rng.integers(0, 256, (h, w, 3), dtype=np.uint8)
    warped, filled, _ = gtwarp.forward_warp(rgb, depth, K, Rt, rt_b)
    c = fid.rendered_correspondence(gtwarp, depth, K, Rt, rt_b)
    assert np.array_equal(fid.render_from_writer(rgb, c["writer"]), warped)
    assert np.array_equal(c["writer"].reshape(h, w) >= 0, filled)
    v = c["valid"]
    q = (c["vi"][v].astype(int), c["ui"][v].astype(int))
    assert np.array_equal(warped[q], rgb[v])
    # collisions happened: fewer valid A pixels than in-frame projections
    in_frame = np.isfinite(c["u"]) & (np.rint(c["u"]) >= 0) & (np.rint(c["u"]) < w)
    in_frame &= (np.rint(c["v"]) >= 0) & (np.rint(c["v"]) < h)
    assert v.sum() < in_frame.sum()


def test_dolly_poses_follow_the_adapter():
    depth = np.array([[1.0, 2.0], [np.nan, 4.0]], dtype=np.float32)  # nanmedian 2
    K = [[1.0, 0, 0], [0, 1.0, 0], [0, 0, 1]]
    R = np.array([[0.0, -1, 0], [1, 0, 0], [0, 0, 1]])
    C = np.array([1.0, 2.0, 3.0])
    Rt = np.concatenate([R, (-R @ C)[:, None]], 1)
    k, rt_src, rt_dst = fid.dolly_poses(depth, K, Rt)
    assert np.array_equal(rt_src, Rt) and np.array_equal(k, np.asarray(K))
    c_dst = -rt_dst[:, :3].T @ rt_dst[:, 3]
    assert np.allclose(c_dst, C + 0.8 * 2.0 * R[0])  # baseline along the camera's +x
    assert np.array_equal(rt_dst[:, :3], R)


def test_index_to_norm_matches_the_pixel_centre_grid():
    import geowarp_v2_lib as lib

    g = lib.normalized_grid(3, 5)[0].numpy()
    assert np.allclose(fid.index_to_norm(np.arange(5), 5), g[0, :, 0])
    assert np.allclose(fid.index_to_norm(np.arange(3), 3), g[:, 0, 1])


def test_sample_at_centres_is_exact_on_the_same_grid_and_linear_across_grids():
    f = torch.randn(1, 6, 8, 3)
    assert np.allclose(fid.sample_at_centres(f, 6, 8), f[0].double().numpy(), atol=1e-6)
    # a field linear in the normalised x coordinate, sampled from 16x16 onto 12x12
    import geowarp_v2_lib as lib

    big = lib.normalized_grid(16, 16)  # (1, 16, 16, 2): value = position
    small = fid.sample_at_centres(big, 12, 12)
    want = lib.normalized_grid(12, 12)[0].double().numpy()
    inner = np.s_[1:-1, 1:-1]  # bilinear is exact away from the border clamp
    assert np.allclose(small[inner], want[inner], atol=1e-6)


def test_thresholds_are_the_preregistered_ones():
    assert fid.F1_MEDIAN_RANGE == (0.69, 2.77)
    assert fid.F1_MAX_PX == 8.0
    assert fid.F2_RATIO_MAX == 0.5
    assert fid.F2_CELLS == ("replay_megadepth", "replay_bmvs")


# F1: output pinning and the per-refiner report
def test_f1_output_dir_pins_device_and_kernel(tmp_path):
    assert {"device", "local_corr", "setting", "checkpoint"} <= set(fid.F1_META_KEYS)
    meta = {k: "x" for k in fid.F1_META_KEYS} | {"device": "cpu", "local_corr": "native"}
    fid.check_or_write_meta(tmp_path / "f1_meta.json", meta, fid.F1_META_KEYS)
    fid.check_or_write_meta(tmp_path / "f1_meta.json", dict(meta), fid.F1_META_KEYS)
    for change in ({"device": "cuda"}, {"local_corr": "fused"}):
        with pytest.raises(SystemExit, match="another setup"):
            fid.check_or_write_meta(tmp_path / "f1_meta.json", meta | change, fid.F1_META_KEYS)


def test_capture_forward_holds_the_forward_output_and_removes_its_hook():
    class Model(torch.nn.Module):
        def forward(self, x):
            return {"refiner_4_AB": {"warp": x}, "warp_AB": x + 1}

        def match(self, x):  # like RoMaV2.match: calls forward, returns something else
            return {"final": self(x)["warp_AB"]}

    m = Model()
    with fid.capture_forward(m) as fwd:
        out = m.match(torch.ones(2))
    assert torch.equal(fwd["refiner_4_AB"]["warp"], torch.ones(2))
    assert torch.equal(out["final"], torch.full((2,), 2.0))
    assert not m._forward_hooks


def _stride_fwd(R: int, off_px, prec):
    """forward()-shaped refiner_4/2_AB outputs on an R x R match grid: warp = the
    stride's own pixel-centre grid + a constant offset of off_px match-grid pixels,
    confidence = (logit, p00, p10, p11) constant."""
    import geowarp_v2_lib as lib

    out = {}
    for s in (4, 2):
        h = R // s
        warp = lib.normalized_grid(h, h) + torch.tensor(off_px) * 2 / R
        conf = torch.empty(1, h, h, 4)
        conf[..., 0] = 3.0
        conf[..., 1:] = torch.tensor(prec)
        out[f"refiner_{s}_AB"] = {"warp": warp, "confidence": conf}
    return out


def test_stride_records_use_match_grid_pixels_and_report_the_own_grid_reading():
    R, H = 64, 16  # match grid 64, A image 16 x 16 (GT = identity at the A pixel centres)
    p00, p10, p11 = 0.5, 0.1, 0.8
    rx, ry = 1.5, -0.5  # match-grid pixels
    want = p00 * rx * rx + 2 * p10 * rx * ry + p11 * ry * ry
    gt = np.stack(
        np.meshgrid(fid.index_to_norm(np.arange(H), H), fid.index_to_norm(np.arange(H), H)), -1
    )
    valid = np.ones((H, H), bool)
    recs = fid.stride_d2_records(
        _stride_fwd(R, (rx, ry), (p00, p10, p11)), gt, valid, (R / 2, R / 2)
    )
    used = {"verified": True, "flow_target": 4.0, **recs}
    # the gated stride-1 entries, from the same field (the summary needs them)
    for name in ("rendered", "continuous"):
        used[name] = recs["rendered_s4"]
        used[f"{name}_counts"] = recs["rendered_s4_counts"]
    summ = fid.f1_summarize([used])["strides"]
    for s in (4, 2):
        st = fid.D2Stats.from_record(recs[f"rendered_s{s}"])
        assert st.n == H * H and recs[f"rendered_s{s}_counts"]["n_gate"] == H * H
        assert st.sum_d2 / st.n == pytest.approx(want, rel=1e-5)
        e = summ[f"refiner_{s}"]
        assert e["mean_d2_model_grid_px"] == pytest.approx(want, rel=1e-5)
        assert e["median_d2_model_grid_px"] == pytest.approx(want, rel=0.03)  # histogram
        assert e["median_d2_if_own_grid_unit"] == pytest.approx(e["median_d2_model_grid_px"] / s**2)
        assert e["mean_d2_if_own_grid_unit"] == pytest.approx(want / s**2, rel=1e-5)
        assert e["pairs"] == 1 and e["stride"] == s
    assert summ["refiner_1"]["stride"] == 1
    # the 8 px mask of the gate applies in the same unit
    far = fid.stride_d2_records(
        _stride_fwd(R, (8.5, 0.0), (p00, p10, p11)), gt, valid, (R / 2, R / 2)
    )
    assert far["rendered_s4_counts"]["n_gate"] == 0 and far["rendered_s2_counts"]["n_gate"] == 0


def test_f1_summary_without_stride_records_reports_zero_pairs():
    r, prec = calibrated_field(1000, 7)
    _, out = run_d2(r, prec)
    s = fid.D2Stats()
    s.add(out["d2"], out["sigma"], out["r2"])
    counts = {k: out[k] for k in ("n_valid", "n_gate", "n_bad_det")}
    rec = {"verified": True, "flow_target": 2.0, "rendered": s.to_record()}
    rec |= {"continuous": s.to_record(), "rendered_counts": counts, "continuous_counts": counts}
    summ = fid.f1_summarize([rec])
    assert summ["strides"]["refiner_4"]["pairs"] == 0 and summ["strides"]["refiner_1"]["pairs"] == 1


# F2: the schedule, its extension, the verdict
def test_f2_plan_defaults_to_the_gate_and_extends_the_same_streams():
    sched, n_gate = fid.f2_plan(100, None, None)
    assert n_gate == 200 and sched == fid.f2_schedule(100)
    long, n_gate = fid.f2_plan(100, 800, None)
    assert n_gate == 200 and len(long) == 800 and long[:200] == sched
    for cell in fid.F2_CELLS:
        assert [j for _, c, j in long if c == cell] == list(range(400))
    assert fid.f2_plan(100, 800, 3)[0] == sched[:3]
    assert len(fid.f2_plan(1, 3, None)[0]) == 3
    with pytest.raises(SystemExit, match="below the gate"):
        fid.f2_plan(100, 150, None)


def test_f2_verdict_stays_the_gates_when_extended():
    gate = {"N": 200, "PASS": True}
    ext = {"N": 800, "PASS": False}
    out, passed = fid.f2_final(ext, 800, 200, gate)
    assert passed and out["gate_PASS"] and out["gate_summary"] == gate and out["complete"]
    out, passed = fid.f2_final({"N": 200, "PASS": False}, 200, 200, None)
    assert not passed and out["complete"] and "gate_summary" not in out
    out, passed = fid.f2_final({"N": 2, "PASS": True}, 2, 200, None)
    assert passed and not out["complete"]


def test_f2_cli_has_no_pre_recipe_flags():
    for flag in ("--cfg-dir", "--md-scenes"):
        with pytest.raises(SystemExit):
            fid.parse_args(["f2", flag, "x"])
    a = fid.parse_args(["f2", "--n-batches-max", "800", "--resume"])
    assert (a.n_batches_max, a.n_per_cell, a.resume) == (800, 100, True)


# F2: the recipe path, and end to end on CPU
def _clone() -> Path | None:
    to = pytest.importorskip("tests.unit.test_geowarp_v2_objective")
    return to.CLONE


@pytest.fixture
def v2_trainer():
    clone = _clone()
    if clone is None:
        pytest.skip("patched romatch clone not found")
    sys.path.insert(0, str(REPO / "scripts" / "training"))
    return pytest.importorskip("train_geowarp_v2", reason="trainer needs the patched RoMa clone")


def test_f2_reads_round_1_through_the_trainers_recipe_cli(v2_trainer):
    a = fid.parse_args(["f2", "--res", "160", "--data-root", "/x"])
    targs = v2_trainer.parse_args(fid.f2_trainer_argv(a))
    round1 = json.loads(fid.F2_RECIPE.read_text(encoding="utf-8"))
    assert fid.F2_RECIPE.name == "v2_round1_current.json"
    assert targs.recipe_path == "configs/recipes/v2_round1_current.json"
    assert (targs.ht, targs.wt, targs.batch_size, targs.seed) == (160, 160, 2, 0)
    assert targs.hypersim_tranches == [1, 2] and targs.data_root == "/x"
    assert targs.md_scenes == fid.B_MD_SCENES
    for k in (*fid.LABEL_SETTINGS, "item_key", "multilum_pairs", "shares", "freeze_bn"):
        assert getattr(targs, k) == round1[k], k
    assert isinstance(targs.shares, dict)  # what build_cells takes; apply_shares is v1's CLI


class TinyV2(torch.nn.Module):
    """RoMaV2's parameter groups in miniature: f (frozen), matcher, refiners 4/2/1 and
    refiner_features."""

    def __init__(self) -> None:
        super().__init__()
        torch.manual_seed(0)
        self.f = torch.nn.Linear(1, 1)
        self.f.requires_grad_(False)
        self.matcher = torch.nn.Linear(3, 3)
        self.refiners = torch.nn.ModuleDict({str(s): torch.nn.Linear(3, 6) for s in (4, 2, 1)})
        self.refiner_features = torch.nn.Linear(3, 3)


def tiny_forward_train(model, img_A, img_B, *, b_feats_no_grad=True):
    """forward_train-shaped predictions from TinyV2: warps = pixel-centre grid + small
    learned offsets, refiner confidence (logit, p00 >= 1, |p10| <= 0.1, p11 >= 1)."""
    import geowarp_v2_lib as lib

    B, _, H, W = img_A.shape

    def feats(s):
        return (F.avg_pool2d(img_A, s) - 0.5 * F.avg_pool2d(img_B, s)).permute(0, 2, 3, 1)

    def grid(s):
        return lib.normalized_grid(H // s, W // s).expand(B, H // s, W // s, 2)

    m = model.matcher(feats(4))
    tok = model.matcher(feats(16)).reshape(B, -1, 3)
    attn = (tok @ tok.transpose(1, 2)).reshape(B, H // 16, W // 16, H // 16, W // 16)
    preds = {
        "matcher": {
            "warp_AB": grid(4) + 0.01 * m[..., :2],
            "confidence_AB": m[..., 2:3],
            "attn_AB_logits": attn,
        }
    }
    for s in (4, 2, 1):
        x = feats(s)
        o = model.refiners[str(s)](x + model.refiner_features(x))
        conf = torch.cat(
            [
                o[..., :1],
                F.softplus(o[..., 1:2]) + 1,
                0.1 * torch.tanh(o[..., 2:3]),
                F.softplus(o[..., 3:4]) + 1,
            ],
            dim=-1,
        )
        preds[f"refiner_{s}_AB"] = {"warp": grid(s) + 0.01 * o[..., 4:6], "confidence": conf}
    return preds


class PlaneCell(torch.utils.data.Dataset):
    """Items a function of their index (Draw keys accepted): two random images of a
    fronto-parallel plane at depth 1000 seen from two cameras a small step apart."""

    accepts_draws = True

    def __init__(self, n: int, res: int, salt: int) -> None:
        self.n, self.res, self.salt = n, res, salt

    def __len__(self) -> int:
        return self.n

    def __getitem__(self, key):
        import geowarp_v2_lib as lib
        import sampling

        i, epoch, repeat = sampling.split_key(key)
        g = torch.Generator().manual_seed(1000 * self.salt + 100 * epoch + 10 * repeat + i)
        r = self.res
        im = lib.imagenet_normalize(torch.rand(2, 3, r, r, generator=g))
        K = torch.tensor([[float(r), 0, r / 2], [0, float(r), r / 2], [0, 0, 1]])
        T = torch.eye(4)
        T[:3, 3] = (torch.rand(3, generator=g) - 0.5) * 4.0
        return {
            "im_A": im[0],
            "im_B": im[1],
            "im_A_depth": torch.full((r, r), 1000.0),
            "im_B_depth": torch.full((r, r), 1000.0),
            "T_1to2": T,
            "K1": K,
            "K2": K.clone(),
        }


def install_f2_standins() -> None:
    """For the F2 subprocess: the trainer's model setup, the cell builder and the
    forward replaced by the tiny CPU stand-ins above; everything else is F2's own."""
    import geowarp_v2_lib as lib
    import train_geowarp as v1
    import train_geowarp_v2 as v2t

    def setup_model(args):
        assert args.cpu_dry, "F2 --cpu must reach setup_model as cpu_dry"
        env = {"weights": "tiny", "local_corr": "native", "torch_flags": {}, "code_sha256": {}}
        return TinyV2(), env, torch.device("cpu")

    def build_cells(args, cell_shares):
        # what F2 used to get wrong: the recipe's shares are a dict, passed as such
        assert isinstance(cell_shares, dict) and cell_shares == args.shares
        ds = {c: PlaneCell(6, args.ht, salt) for salt, c in enumerate(fid.F2_CELLS)}
        return ds, {c: 0.5 for c in ds}, torch.ones(6, dtype=torch.double), {}

    v2t.setup_model = setup_model
    v1.build_cells = build_cells
    lib.forward_train = tiny_forward_train


F2_DRIVER = (
    "import sys; sys.path[:0] = sys.argv[1:5]; del sys.argv[1:5]; "
    "from tests.unit.test_geowarp_v2_fidelity import install_f2_standins, fid; "
    "install_f2_standins(); raise SystemExit(fid.main(sys.argv[1:]))"
)


def _run_f2(clone: Path, out: Path, *args: str) -> subprocess.CompletedProcess:
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": "-1"}
    paths = [str(clone), str(REPO / "scripts" / "training"), str(REPO / "scripts"), str(REPO)]
    argv = ["f2", "--cpu", "--res", "32", "--n-per-cell", "1", "--out", str(out)]
    argv += ["--data-root", str(out.parent / "data"), "--save-every", "1", *args]
    return subprocess.run(
        [sys.executable, "-c", F2_DRIVER, *paths, *argv],
        cwd=REPO,
        env=env,
        capture_output=True,
        text=True,
        timeout=900,
    )


def _summary(out: Path, name: str = "f2_summary.json") -> dict:
    return json.loads((out / name).read_text(encoding="utf-8"))


def test_f2_runs_end_to_end_on_cpu_and_extends_by_resuming(v2_trainer, tmp_path):
    clone = _clone()
    a, b = tmp_path / "split", tmp_path / "straight"
    r = _run_f2(clone, a)
    assert r.returncode in (0, 1), r.stderr[-3000:]
    s = _summary(a)
    assert (s["N"], s["batches_done"], s["n_gate"], s["complete"]) == (2, 2, 2, True)
    assert _summary(a, "f2_summary_gate.json")["N"] == 2
    meta = s["meta"]
    assert meta["recipe"] == "configs/recipes/v2_round1_current.json"
    assert meta["recipe_overrides"] == ["ht=32", "wt=32", "batch_size=2", "hypersim_tranches=[1,2]"]
    round1 = json.loads(fid.F2_RECIPE.read_text(encoding="utf-8"))
    assert meta["label_settings"] == {k: round1[k] for k in fid.LABEL_SETTINGS}
    assert (meta["item_key"], meta["device"], meta["objective_cfg"]["attn_weight"]) == (
        "epoch",
        "cpu",
        1.0,
    )
    for g in fid.F2_GROUPS:
        assert math.isfinite(s["groups"][g]["R_current"]), g
        assert math.isfinite(s["groups"][g]["R_rebuilt"]), g
    # extend the finished F2 to 4 batches; the gate's verdict and file stay
    r = _run_f2(clone, a, "--resume", "--n-batches-max", "4")
    assert r.returncode in (0, 1), r.stderr[-3000:]
    ext = _summary(a)
    assert (ext["N"], ext["batches_done"], ext["n_gate"]) == (4, 4, 2)
    assert ext["gate_summary"]["N"] == 2 and ext["gate_PASS"] == ext["gate_summary"]["PASS"]
    assert r.returncode == (0 if ext["gate_PASS"] else 1)
    assert _summary(a, "f2_summary_gate.json") == ext["gate_summary"]
    # the extension equals a straight 4-batch run along the same keyed schedule
    r = _run_f2(clone, b, "--n-batches-max", "4")
    assert r.returncode in (0, 1), r.stderr[-3000:]
    straight = _summary(b)
    for g in fid.F2_GROUPS:
        for k in ("R_current", "R_rebuilt"):
            assert ext["groups"][g][k] == pytest.approx(straight["groups"][g][k], rel=1e-6), (g, k)
    assert _summary(b, "f2_summary_gate.json") == _summary(a, "f2_summary_gate.json")


# F2 negative controls
NAN = float("nan")


@pytest.mark.parametrize(
    "r, disc, conf",
    [
        ({"correct": 3.0, "a": 6.0, "b": 9.0}, True, True),  # exactly 2 x counts
        ({"correct": 3.0, "a": 5.99, "b": 9.0}, False, False),
        ({"correct": 3.0, "a": 2.0, "b": 9.0}, False, False),
        ({"correct": 3.0, "a": NAN, "b": 9.0}, False, False),
        ({"correct": NAN, "a": 6.0}, False, False),
        ({"correct": 0.0, "a": 0.0}, True, False),  # the letter of the rule: not smallest
        ({"correct": 3.0}, False, False),  # no wrong variant: nothing to discriminate
    ],
)
def test_controls_reading_applies_the_preregistered_rule(r, disc, conf):
    out = fid.controls_reading(r)
    assert out["discriminating"] is disc and out["confirmed"] is conf
    assert out["factor"] == 2.0 and out["R"] == r
    for k, v in r.items():
        if k != "correct" and r["correct"] and math.isfinite(r["correct"]):
            ratio = out["ratio_wrong_over_correct"][k]
            assert (math.isnan(ratio) and math.isnan(v)) or ratio == pytest.approx(v / r["correct"])


def _r_table(attn, prec, decoy=100.0):
    """{series: {group: R}} with the reading's terms in their own groups and a large
    decoy in the other group, which the reading must ignore."""
    t = {}
    for term, group, vals in (
        ("attn_nll", "matcher", attn),
        ("refiner_prec", "refiners_vgg", prec),
    ):
        other = "refiners_vgg" if group == "matcher" else "matcher"
        for variant, v in vals.items():
            t[f"{term}|{variant}"] = {group: v, other: decoy}
    for fam, group in (("matcher_warp", "matcher"), ("refiner_warp", "refiners_vgg")):
        t[f"{fam}|c=1e-3"] = {group: 10.0}
        t[f"{fam}|c=1e-4"] = {group: 5.0}
    for name in fid.CURRENT_TERMS:
        t[f"current|{name}"] = {"matcher" if name.endswith("_16") else "refiners_vgg": 7.0}
    return t


def test_controls_summary_reads_each_term_in_its_own_group():
    attn = {"correct": 3.0, "transposed": 12.0, "shift_x": 6.5}
    prec = {"correct": 3.0, "unit_x2": 7.0, "unit_x0.5": 4.0, "per_grid": 9.0}
    s = fid.controls_summary(_r_table(attn, prec), 200, 0, {"res": 640})
    a, p = s["reading"]["attn_nll"], s["reading"]["refiner_prec"]
    assert (a["group"], p["group"]) == ("matcher", "refiners_vgg")
    assert a["R"] == attn and p["R"] == prec  # the decoy group is not read
    assert a["discriminating"] and a["confirmed"]
    assert not p["discriminating"] and not p["confirmed"]  # unit_x0.5 only 1.33 x
    assert p["ratio_wrong_over_correct"]["unit_x0.5"] == pytest.approx(4.0 / 3.0)
    assert s["all_confirmed"] is False and s["N"] == 200 and s["factor"] == 2.0
    w = s["information"]["warp"]
    assert w["matcher_warp"]["R"] == {"c=1e-3": 10.0, "c=1e-4": 5.0}
    assert w["refiner_warp"]["ratio_c=1e-4_over_c=1e-3"] == pytest.approx(0.5)
    cur = s["information"]["current_per_term"]
    assert set(cur) == set(fid.CURRENT_TERMS)
    assert cur["delta_regression_loss_16"] == {"matcher": 7.0}
    text = fid.controls_text(s)
    assert "attn_nll (matcher): discriminating, confirmed" in text
    assert "refiner_prec (refiners_vgg): NOT discriminating, NOT confirmed" in text
    # both confirmed
    prec_ok = {"correct": 3.0, "unit_x2": 7.0, "unit_x0.5": 6.0, "per_grid": 9.0}
    assert fid.controls_summary(_r_table(attn, prec_ok), 200, 0, {})["all_confirmed"] is True
    # a correct variant that never reached its group reads as NaN: not discriminating
    t = _r_table(attn, prec_ok)
    t["attn_nll|correct"] = {"refiners_vgg": 1.0}
    s = fid.controls_summary(t, 200, 0, {})
    assert math.isnan(s["reading"]["attn_nll"]["R"]["correct"])
    assert not s["reading"]["attn_nll"]["discriminating"]


def test_control_series_are_the_preregistered_variants():
    assert fid.CONTROL_FACTOR == 2.0
    assert fid.CONTROL_GROUP == {"attn_nll": "matcher", "refiner_prec": "refiners_vgg"}
    names = fid.control_series_names()
    want = {
        "refiner_prec|correct",
        "refiner_prec|unit_x2",
        "refiner_prec|unit_x0.5",
        "refiner_prec|per_grid",
        "attn_nll|correct",
        "attn_nll|transposed",
        "attn_nll|shift_x",
        "matcher_warp|c=1e-3",
        "matcher_warp|c=1e-4",
        "refiner_warp|c=1e-3",
        "refiner_warp|c=1e-4",
    }
    want |= {f"current|{n}" for n in fid.CURRENT_TERMS}
    assert set(names) == want and len(names) == len(want) == 19
    assert set(fid.CURRENT_TERMS) == {
        f"delta_{k}_loss_{s}" for k in ("regression", "certainty") for s in (16, 4, 2, 1)
    }


def _objective_helpers():
    to = pytest.importorskip("tests.unit.test_geowarp_v2_objective")
    import geowarp_v2_objective as gobj

    return to, gobj


def test_control_terms_are_the_objectives_families_on_one_forward():
    """The correct variants equal the rebuilt objective's families bit for bit, each
    wrong variant equals its TermVariant objective's family, c = 1e-4 is the cfg
    replaced, and every wrong variant differs from the correct one."""
    from dataclasses import replace

    to, gobj = _objective_helpers()
    c = to.cfg()
    gt_fn = to.synthetic_gt(offset=(0.01, -0.02))
    preds = to.random_preds(seed=3, img=64)
    batch = to.depth_batch(img=64)
    vals, counts = fid.control_terms(fid.control_evaluations(c, gt_fn), preds, batch)
    assert set(vals) == {n for n in fid.control_series_names() if not n.startswith("current|")}
    bd = gobj.build_objective_v2(c, gt_fn=gt_fn).breakdown(preds, batch)
    for fam in ("refiner_prec", "attn_nll"):
        assert torch.equal(vals[f"{fam}|correct"], bd.family(fam)), fam
    for fam in ("matcher_warp", "refiner_warp"):
        assert torch.equal(vals[f"{fam}|c=1e-3"], bd.family(fam)), fam
    c4 = gobj.build_objective_v2(replace(c, c=1e-4), gt_fn=gt_fn).breakdown(preds, batch)
    for fam in ("matcher_warp", "refiner_warp"):
        assert torch.equal(vals[f"{fam}|c=1e-4"], c4.family(fam)), fam
    for term, variants in fid.CONTROL_VARIANTS.items():
        for name, kw in variants.items():
            o = gobj.build_objective_v2(c, gt_fn=gt_fn, variant=gobj.TermVariant(**kw))
            assert torch.equal(vals[f"{term}|{name}"], o.breakdown(preds, batch).family(term))
            if name != "correct":
                assert not torch.equal(vals[f"{term}|{name}"], vals[f"{term}|correct"]), name
    assert counts["correct"]["prec_valid_1"] == bd.counts["prec_valid_1"]
    assert set(counts) == {"correct", "c=1e-4"} | {
        f"{t}|{n}" for t, v in fid.CONTROL_VARIANTS.items() for n in v if n != "correct"
    }


def test_control_evaluations_need_the_rebuilt_knee_and_share_labels():
    from dataclasses import replace

    to, _ = _objective_helpers()
    with pytest.raises(ValueError, match="c = 1e-3"):
        fid.control_evaluations(replace(to.cfg(), c=2e-3), to.synthetic_gt())
    calls = []
    inner = to.synthetic_gt()

    def counting(batch, h, w):
        calls.append((id(batch), h, w))
        return inner(batch, h, w)

    evals = fid.control_evaluations(to.cfg(), counting)
    b1, b2 = to.depth_batch(), to.depth_batch()
    fid.control_terms(evals, to.random_preds(grad=False), b1)
    assert sorted(calls) == sorted((id(b1), h, h) for h in (2, 8, 16, 32))  # once per grid
    fid.control_terms(evals, to.random_preds(grad=False), b2)
    assert len(calls) == 8  # a new batch builds its own labels


def test_current_per_term_tensors_add_up_to_the_current_objective(v2_trainer, monkeypatch):
    to, gobj = _objective_helpers()
    rl = pytest.importorskip("romatch.losses.robust_loss")
    monkeypatch.setattr(rl.wandb, "log", lambda *a, **k: None)
    nm = torch.zeros(2, 32, 32)
    nm[:, 5:20, 7:15] = 1.0
    batch = to.depth_batch(t=(3.0, -2.0, 1.0), nomatch=nm)
    current = gobj.build_objective_current(to.cfg())
    preds = to.make_preds(offset=(0.004, -0.002), logit=0.7, grad=True)
    loss, terms = fid.current_term_tensors(current, preds, batch)
    assert set(terms) == set(fid.CURRENT_TERMS)
    assert all(t.requires_grad for t in terms.values())
    ce = 0.01  # lib.LOSS_KWARGS ce_weight: the certainty terms' weight in the total
    weighted = {
        n: (ce if "certainty" in n else 1.0) * t for n, t in terms.items()
    }  # tot = sum over scales of ce * certainty + regression
    assert torch.allclose(sum(weighted.values()), loss, rtol=1e-6, atol=0)
    leaves = to._leaves(preds)
    g_tot = torch.autograd.grad(loss, leaves, retain_graph=True, allow_unused=True)
    g_sum = [None] * len(leaves)
    for t in weighted.values():
        for i, g in enumerate(torch.autograd.grad(t, leaves, retain_graph=True, allow_unused=True)):
            if g is not None:
                g_sum[i] = g if g_sum[i] is None else g_sum[i] + g
    for a, b in zip(g_tot, g_sum, strict=True):
        assert (a is None) == (b is None) and (a is None or torch.allclose(a, b, atol=1e-7))
    # the tap is gone and the plain call logs the same values
    g = type(current.losses).forward.__globals__
    assert type(g["wandb"]).__name__ != "_TermTap"
    loss2, floats = current(preds, batch)
    assert torch.equal(loss2, loss)
    assert all(floats[n] == float(t) for n, t in terms.items())


CONTROLS_DRIVER = (
    "import sys; sys.path[:0] = sys.argv[1:5]; del sys.argv[1:5]; "
    "import torch; assert torch.cuda.is_available() is False, 'CUDA visible'; "
    "from tests.unit.test_geowarp_v2_fidelity import install_f2_standins, fid; "
    "install_f2_standins(); raise SystemExit(fid.main(sys.argv[1:]))"
)


def _run_controls(clone: Path, runs: Path, out: Path, *args: str) -> subprocess.CompletedProcess:
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": "-1"}
    paths = [str(clone), str(REPO / "scripts" / "training"), str(REPO / "scripts"), str(REPO)]
    argv = ["f2", "--controls", "--cpu", "--res", "32", "--n-per-cell", "1"]
    argv += ["--runs-root", str(runs), "--data-root", str(runs / "data"), "--save-every", "1"]
    argv += (["--out", str(out)] if out else []) + list(args)
    return subprocess.run(
        [sys.executable, "-c", CONTROLS_DRIVER, *paths, *argv],
        cwd=REPO,
        env=env,
        capture_output=True,
        text=True,
        timeout=900,
    )


def test_f2_controls_run_end_to_end_on_cpu_and_reproduce_f2(v2_trainer, tmp_path):
    """f2 --controls on 2 batches at 32 px with the GPU hidden: every series gets an R
    in its group, the correct variants reproduce the gated F2 per-term R on the same
    batches exactly (CPU), the gated F2 files are untouched, and --limit + --resume
    equals a straight run."""
    clone = _clone()
    runs = tmp_path / "runs"
    f2_out = runs / "geowarp_v2" / "fidelity_f2"
    r = _run_f2(clone, f2_out)
    assert r.returncode in (0, 1), r.stderr[-3000:]
    f2_gate = _summary(f2_out, "f2_summary_gate.json")
    before = {p.name: p.read_bytes() for p in f2_out.iterdir()}

    r = _run_controls(clone, runs, None)
    assert r.returncode == 0, r.stderr[-3000:]
    out = runs / "geowarp_v2" / "fidelity_f2_controls"  # the default output dir
    s = _summary(out, "controls_summary.json")
    assert (s["N"], s["batches_done"], s["n_gate"], s["complete"]) == (2, 2, 2, True)
    assert _summary(out, "controls_summary_gate.json")["N"] == 2
    assert {p.name: p.read_bytes() for p in f2_out.iterdir()} == before
    assert s["meta"]["device"] == "cpu" and s["meta"]["gate"] == "F2-controls"
    for term, group in fid.CONTROL_GROUP.items():
        for name, v in s["reading"][term]["R"].items():
            assert math.isfinite(v), (term, name)
        assert s["reading"][term]["group"] == group
    per_term = {**f2_gate["groups"]["matcher"]["R_per_term"]}
    per_term |= f2_gate["groups"]["refiners_vgg"]["R_per_term"]
    rt = s["R"]
    assert rt["attn_nll|correct"]["matcher"] == pytest.approx(per_term["attn_nll"], rel=1e-9)
    assert rt["refiner_prec|correct"]["refiners_vgg"] == pytest.approx(
        per_term["refiner_prec"], rel=1e-9
    )
    assert rt["matcher_warp|c=1e-3"]["matcher"] == pytest.approx(per_term["matcher_warp"], rel=1e-9)
    assert rt["refiner_warp|c=1e-3"]["refiners_vgg"] == pytest.approx(
        per_term["refiner_warp"], rel=1e-9
    )
    ref = s["f2_gate_reference"]
    assert ref["same_setup"] is True and ref["R_per_term"]["attn_nll"] == per_term["attn_nll"]
    for name in fid.CURRENT_TERMS:
        group = "matcher" if name.endswith("_16") else "refiners_vgg"
        assert math.isfinite(rt[f"current|{name}"][group]), name
    text = (out / "controls_summary.txt").read_text(encoding="utf-8")
    assert "attn_nll (matcher):" in text and "refiner_prec (refiners_vgg):" in text
    log = fid.jsonl_records(out / "controls_batches.jsonl")
    assert [rec["k"] for rec in log] == [0, 1]
    assert set(log[0]["values"]) == set(fid.control_series_names())

    # --limit 1, then --resume to the end: the same numbers as the straight run
    split = tmp_path / "split"
    r = _run_controls(clone, runs, split, "--limit", "1")
    assert r.returncode == 0, r.stderr[-3000:]
    assert _summary(split, "controls_summary.json")["complete"] is False
    r = _run_controls(clone, runs, split, "--resume")
    assert r.returncode == 0, r.stderr[-3000:]
    s2 = _summary(split, "controls_summary.json")
    assert s2["N"] == 2
    for series, groups in s["R"].items():
        for g, v in groups.items():
            assert s2["R"][series][g] == pytest.approx(v, rel=1e-6), (series, g)
    # an existing state without --resume refuses
    r = _run_controls(clone, runs, split)
    assert r.returncode != 0 and "--resume" in r.stderr
