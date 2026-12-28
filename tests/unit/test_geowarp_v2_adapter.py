"""Check the RoMa v2 objective adapter on synthetic tensors.

Loss tests use the patched RobustLosses from external/clones/roma_v1."""

# ruff: noqa: N802, N806  (img_A, H, W, A, B, K: romav2 / geometry names)
from __future__ import annotations

import importlib.util
import sys
import types
from collections import OrderedDict
from pathlib import Path

import pytest
import torch
from torch import nn

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "scripts" / "training"))
sys.path.insert(0, str(REPO / "scripts"))

import geowarp_v2_lib as lib  # noqa: E402

CLONE_LOSS = REPO / "external" / "clones" / "roma_v1" / "romatch" / "losses" / "robust_loss.py"
IMG = 16  # image side; matcher and refiner_4 at 4x4, refiner_2 8x8, refiner_1 16x16


# fixtures
def grid(h: int, w: int, b: int = 1) -> torch.Tensor:
    return lib.normalized_grid(h, w).expand(b, h, w, 2).clone()


def fake_preds(b: int = 2, *, offset=(0.0, 0.0), logit: float = 10.0, img: int = IMG) -> dict:
    """v2-shaped predictions: matcher warp at stride 4 with a 1-channel
    confidence, refiners at strides 4/2/1 with 4-channel confidence (overlap
    logit + 3 precision params). Warps are grid + offset (normalised)."""
    off = torch.tensor(offset)

    def stage(stride: int, conf_dim: int):
        h = img // stride
        warp = grid(h, h, b) + off
        conf = torch.full((b, h, h, conf_dim), -50.0)  # precision channels: junk on purpose
        conf[..., 0] = logit
        return warp, conf

    mw, mc = stage(4, 1)
    preds = {"matcher": {"warp_AB": mw, "confidence_AB": mc}}
    for s in (4, 2, 1):
        w, c = stage(s, 4)
        preds[f"refiner_{s}_AB"] = {"warp": w, "confidence": c}
    return preds


def identity_batch(b: int = 2, img: int = IMG, nomatch: torch.Tensor | None = None) -> dict:
    """Identity pose, equal intrinsics at the depth resolution, constant depth:
    the GT warp is the identity. Depth 1000, not 2: V1 warp_kpts divides by
    (z + 1e-4) (utils.py:423), a 5e-5 relative bias at z = 2 that is visible
    against the stride-1 Charbonnier knee (1e-4)."""
    K = torch.tensor([[float(img), 0, img / 2], [0, float(img), img / 2], [0, 0, 1]])
    batch = {
        "im_A_depth": torch.full((b, img, img), 1000.0),
        "im_B_depth": torch.full((b, img, img), 1000.0),
        "T_1to2": torch.eye(4).expand(b, 4, 4).clone(),
        "K1": K.expand(b, 3, 3).clone(),
        "K2": K.expand(b, 3, 3).clone(),
    }
    if nomatch is not None:
        batch["nomatch_B"] = nomatch
    return batch


@pytest.fixture
def patched_losses(monkeypatch):
    """The patched RobustLosses class, wandb logging stubbed out."""
    if not CLONE_LOSS.is_file():
        pytest.skip("external/clones/roma_v1 (patched romatch) not present")
    romatch = pytest.importorskip("romatch")
    monkeypatch.setattr(romatch, "GLOBAL_STEP", 0, raising=False)
    spec = importlib.util.spec_from_file_location("_geowarp_patched_robust_loss", CLONE_LOSS)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    logs: dict[str, float] = {}
    mod.wandb = types.SimpleNamespace(
        log=lambda d, step=None: logs.update({k: float(v) for k, v in d.items()})
    )
    assert "nomatch_B" in Path(CLONE_LOSS).read_text(encoding="utf-8")
    mod.RobustLosses.logs = logs  # per-term values of the last call, by wandb key
    return mod.RobustLosses


def floor_term(s: int) -> float:
    """Charbonnier at EPE 0 is c_s**alpha per scale, not 0 (alpha 0.5, c 1e-4)."""
    a, c = lib.LOSS_KWARGS["alpha"], lib.LOSS_KWARGS["c"]
    return (c * s) ** a


# get_gt_warp marks the last row/column invalid at full resolution (stride 1:
# 225 of 256 pixels covisible at 16x16), so the stride-1 certainty term is not
# ~0 for an all-confident prediction; scales 16/4/2 are fully covisible here.
FULLY_COVISIBLE = (16, 4, 2)


# un-normalisation
def test_unnormalize_round_trip_and_range_check():
    x = torch.rand(2, 3, 8, 8)
    n = lib.imagenet_normalize(x)
    assert torch.allclose(lib.unnormalize_imagenet(n), x, atol=1e-6)
    lib.check_unit_range(lib.unnormalize_imagenet(n))
    with pytest.raises(ValueError, match="outside"):
        lib.check_unit_range(n)  # cell tensors fed straight to v2 = double normalisation


def test_unnormalize_uses_imagenet_stats_per_channel():
    x = torch.zeros(1, 3, 1, 1)
    assert torch.allclose(lib.unnormalize_imagenet(x).flatten(), torch.tensor(lib.IMAGENET_MEAN))


# adapter shape, order, channels
def test_v2_corresps_key_order_shapes_and_channels():
    preds = fake_preds(b=2)
    # make x and y distinguishable and the overlap logit unique to channel 0
    preds["refiner_2_AB"]["warp"][..., 0] = 0.3
    preds["refiner_2_AB"]["warp"][..., 1] = -0.7
    preds["refiner_2_AB"]["confidence"][..., 0] = 1.25
    out = lib.v2_corresps(preds)
    assert list(out.keys()) == [16, 4, 2, 1]
    expect_hw = {16: 4, 4: 4, 2: 8, 1: 16}
    for k, hw in expect_hw.items():
        assert out[k]["flow"].shape == (2, 2, hw, hw)
        assert out[k]["certainty"].shape == (2, 1, hw, hw)
        assert out[k]["flow"].dtype == torch.float32
    assert torch.all(out[2]["flow"][:, 0] == 0.3)  # channel 0 = x
    assert torch.all(out[2]["flow"][:, 1] == -0.7)  # channel 1 = y
    assert torch.all(out[2]["certainty"] == 1.25)  # logit from channel 0 only
    # the matcher's stride-4 output sits under key 16
    assert torch.equal(out[16]["flow"], preds["matcher"]["warp_AB"].permute(0, 3, 1, 2))


def test_v2_corresps_bchw_matches_pixel_positions():
    """A value planted at pixel (row 1, col 3) lands at [..., 1, 3] after the
    channels-last -> channels-first permute (no transposed axes)."""
    preds = fake_preds(b=1)
    preds["refiner_1_AB"]["warp"][0, 1, 3] = torch.tensor([0.9, -0.9])
    out = lib.v2_corresps(preds)[1]["flow"]
    assert out[0, 0, 1, 3] == pytest.approx(0.9) and out[0, 1, 1, 3] == pytest.approx(-0.9)


def test_gate_thresholds_at_560():
    assert lib.gate_thresholds_px(560) == pytest.approx({4: 35.0, 2: 8.75, 1: 4.375})


# adapter through the patched RobustLosses
def test_perfect_flow_gives_the_charbonnier_floor(patched_losses):
    obj = patched_losses(**lib.LOSS_KWARGS)
    loss = obj(lib.v2_corresps(fake_preds()), identity_batch())
    assert torch.isfinite(loss)
    logs = patched_losses.logs
    for s in lib.LOSS_KEYS:  # every key was evaluated, each at its own floor
        assert logs[f"delta_regression_loss_{s}"] == pytest.approx(floor_term(s), abs=5e-4)
    for s in FULLY_COVISIBLE:
        assert logs[f"delta_certainty_loss_{s}"] < 1e-3
    assert logs["train_pck_05"] == 1.0


def test_wrong_flow_costs_more(patched_losses):
    obj = patched_losses(**lib.LOSS_KWARGS)
    good = obj(lib.v2_corresps(fake_preds()), identity_batch())
    bad = obj(lib.v2_corresps(fake_preds(offset=(0.05, 0.0))), identity_batch())
    assert float(bad) > float(good) + 0.01


def test_precision_channels_do_not_reach_the_loss(patched_losses):
    obj = patched_losses(**lib.LOSS_KWARGS)
    a = fake_preds()
    b = fake_preds()
    for s in (4, 2, 1):
        b[f"refiner_{s}_AB"]["confidence"][..., 1:] = 123.0
    assert float(obj(lib.v2_corresps(a), identity_batch())) == pytest.approx(
        float(obj(lib.v2_corresps(b), identity_batch())), abs=1e-7
    )


def test_nomatch_B_turns_certainty_target_to_zero(patched_losses):
    obj = patched_losses(**lib.LOSS_KWARGS)
    nm = torch.zeros(2, IMG, IMG)
    nm[:, :, : IMG // 2] = 1.0  # left half of B destroyed -> left half of A has no match
    base = float(obj(lib.v2_corresps(fake_preds(logit=10.0)), identity_batch()))
    confident = float(obj(lib.v2_corresps(fake_preds(logit=10.0)), identity_batch(nomatch=nm)))
    assert confident > base + 0.01  # confident on pixels whose target is now 0

    # predicting "no match" exactly where nomatch_B is set recovers a low loss
    preds = fake_preds(logit=10.0)
    for key, stride in (
        ("matcher", 4),
        ("refiner_4_AB", 4),
        ("refiner_2_AB", 2),
        ("refiner_1_AB", 1),
    ):
        conf = preds[key]["confidence_AB" if key == "matcher" else "confidence"]
        conf[:, :, : (IMG // stride) // 2, 0] = -10.0
    abstain = float(obj(lib.v2_corresps(preds), identity_batch(nomatch=nm)))
    assert abstain < confident
    logs = patched_losses.logs
    for s in FULLY_COVISIBLE:
        assert logs[f"delta_certainty_loss_{s}"] < 1e-3  # targets: 0 left, 1 right
        assert logs[f"delta_regression_loss_{s}"] == pytest.approx(floor_term(s), abs=5e-4)


def test_first_key_at_or_below_8_raises_name_error(patched_losses):
    """The seeding rule behind key 16: without a scale > local_largest_scale first,
    RobustLosses reads an unbound prev_epe (UnboundLocalError is a NameError)."""
    corr = lib.v2_corresps(fake_preds())
    del corr[16]
    with pytest.raises(NameError):
        patched_losses(**lib.LOSS_KWARGS)(corr, identity_batch())


def test_matcher_error_gates_refiner_4(patched_losses):
    """A matcher EPE above the 0.125 normalised gate removes refiner_4's
    regression term: a wrong refiner_4 then costs only its BCE, not its EPE."""
    obj = patched_losses(**lib.LOSS_KWARGS)
    preds = fake_preds()
    preds["matcher"]["warp_AB"] += 0.5  # matcher far off: gate closes for refiner_4
    preds["refiner_4_AB"]["warp"] += 0.3  # refiner_4 also off
    gated = lib.v2_corresps(preds)
    preds2 = fake_preds()
    preds2["matcher"]["warp_AB"] += 0.5
    ungated_ref4_ok = lib.v2_corresps(preds2)
    # refiner_4's error contributes ~nothing because it is not supervised there;
    # downstream gates read refiner_4's EPE, so compare only through key 4 by
    # dropping scales 2 and 1
    for c in (gated, ungated_ref4_ok):
        del c[2], c[1]
    assert float(obj(gated, identity_batch())) == pytest.approx(
        float(obj(ungated_ref4_ok, identity_batch())), abs=1e-6
    )


# parameters, LR, guard
class FakeRoMa(nn.Module):
    def __init__(self, stray: bool = False):
        super().__init__()
        self.f = nn.Linear(2, 2)
        for p in self.f.parameters():
            p.requires_grad = False
        self.matcher = nn.Linear(2, 2)
        self.refiners = nn.ModuleDict({"4": nn.Linear(2, 2), "2": nn.Linear(2, 2)})
        self.refiner_features = nn.Sequential(nn.Conv2d(3, 4, 3), nn.BatchNorm2d(4))
        if stray:
            self.extra = nn.Linear(2, 2)


def test_partition_params_groups_and_failures():
    g = lib.partition_params(FakeRoMa().named_parameters())
    assert [n for n, _ in g["matcher"]] == ["matcher.weight", "matcher.bias"]
    assert len(g["refiners"]) == 4 and len(g["features"]) == 4
    with pytest.raises(RuntimeError, match="outside the known groups"):
        lib.partition_params(FakeRoMa(stray=True).named_parameters())
    m = FakeRoMa()
    m.f.weight.requires_grad = True
    with pytest.raises(RuntimeError, match="frozen descriptor"):
        lib.partition_params(m.named_parameters())


def test_group_lrs_at_effective_batch_8():
    lrs = lib.group_lrs(8)
    assert lrs["matcher"] == pytest.approx(2.5e-5)
    assert lrs["refiners"] == pytest.approx(5e-5)
    assert lrs["features"] == pytest.approx(5e-6)  # v1's absolute VGG LR
    # v1's decoder formula is the same rule at batch 32
    assert lib.group_lrs(8, refine_batch=32)["refiners"] == pytest.approx(8 * 1e-4 / 8)


def test_non_finite_guard_skips_then_aborts():
    g = lib.NonFiniteGuard(max_consecutive=3)
    assert g.check(1.0)
    assert not g.check(float("nan"))
    assert not g.check(float("inf"))
    assert g.check(0.5) and g.consecutive == 0 and g.total_skipped == 2
    g.check(float("nan"))
    g.check(float("nan"))
    with pytest.raises(RuntimeError, match="consecutive"):
        g.check(float("nan"))


def test_group_grad_norms_propagate_nan():
    m = FakeRoMa()
    groups = lib.partition_params(m.named_parameters())
    for _, p in groups["matcher"]:
        p.grad = torch.full_like(p, 1.0)
    norms = lib.group_grad_norms(groups)
    assert norms["matcher"] == pytest.approx(6**0.5)  # 4 weights + 2 biases
    assert norms["refiners"] == 0.0
    groups["refiners"][0][1].grad = torch.full_like(groups["refiners"][0][1], float("nan"))
    assert not torch.isfinite(torch.tensor(lib.group_grad_norms(groups)["total"]))


# checkpoint filter and strict missing-keys check
def ckpt_of(model: nn.Module) -> dict:
    return {
        "model": lib.strip_excluded(model.state_dict()),
        "base": lib.BASE_TAG,
        "base_sha256": lib.ROMAV2_SHA256,
        "excluded_prefixes": list(lib.EXCLUDED_PREFIXES),
    }


def test_checkpoint_round_trip_restores_everything_but_f():
    src, dst = FakeRoMa(), FakeRoMa()
    with torch.no_grad():
        for p in src.parameters():
            p.add_(1.0)
    ck = ckpt_of(src)
    assert not any(k.startswith("f.") for k in ck["model"])
    f_before = dst.f.weight.clone()
    lib.load_v2_weights(dst, ck)
    assert torch.equal(dst.matcher.weight, src.matcher.weight)
    assert torch.equal(dst.refiner_features[1].running_mean, src.refiner_features[1].running_mean)
    assert torch.equal(dst.f.weight, f_before)  # frozen base left as built


def test_checkpoint_load_fails_loud():
    src = FakeRoMa()
    ck = ckpt_of(src)
    del ck["model"]["matcher.bias"]
    with pytest.raises(RuntimeError, match="not restored"):
        lib.load_v2_weights(FakeRoMa(), ck)
    ck = ckpt_of(src)
    ck["model"]["bogus.weight"] = torch.zeros(1)
    with pytest.raises(RuntimeError, match="unexpected"):
        lib.load_v2_weights(FakeRoMa(), ck)
    ck = ckpt_of(src)
    ck["base_sha256"] = "0" * 64
    with pytest.raises(RuntimeError, match="sha256"):
        lib.load_v2_weights(FakeRoMa(), ck)


def test_one_model_per_process_guard(monkeypatch):
    built = []

    class FakeRoMaV2:
        class Cfg:
            def __init__(self, **kw):
                self.kw = kw

        def __init__(self, cfg):
            built.append(cfg.kw)

    monkeypatch.setitem(sys.modules, "romav2", types.SimpleNamespace(RoMaV2=FakeRoMaV2))
    monkeypatch.setitem(lib._BUILT, "n", 0)
    lib.build_romav2(setting="base", compile=False)
    assert built == [{"setting": "base", "compile": False}]
    with pytest.raises(RuntimeError, match="one model per process"):
        lib.build_romav2()


def test_load_rejects_foreign_excluded_prefixes():
    """The prefixes are pinned: a file declaring "matcher." excluded must not load
    with the matcher silently left at base weights."""
    src = FakeRoMa()
    ck = ckpt_of(src)
    ck["model"] = lib.strip_excluded(src.state_dict(), ("f.", "matcher."))
    ck["excluded_prefixes"] = ["f.", "matcher."]
    with pytest.raises(RuntimeError, match="excluded_prefixes"):
        lib.load_v2_weights(FakeRoMa(), ck)


# checkpoint files: weights hash, atomic save, slimming
def full_ckpt(model: nn.Module) -> dict:
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-3)
    for p in model.parameters():
        if p.requires_grad:
            p.grad = torch.ones_like(p)
    opt.step()
    sched = torch.optim.lr_scheduler.MultiStepLR(opt, milestones=[], gamma=0.2)
    return {**ckpt_of(model), "optimizer": opt.state_dict(), "lr_scheduler": sched.state_dict()}


def test_state_dict_sha256_tracks_weights_only():
    m = FakeRoMa()
    sd = lib.strip_excluded(m.state_dict())
    h = lib.state_dict_sha256(sd)
    assert h == lib.state_dict_sha256(OrderedDict(reversed(list(sd.items()))))  # key order
    sd2 = OrderedDict((k, v.clone()) for k, v in sd.items())
    sd2["matcher.bias"][0] += 1e-6
    assert lib.state_dict_sha256(sd2) != h
    # 0-dim int buffer (BN num_batches_tracked) hashes without error
    assert any(v.dim() == 0 for v in sd.values())


def test_slimming_changes_the_file_but_not_the_weights_hash(tmp_path):
    """Review finding 1: the probe sidecar pins state_dict_sha256, which must
    survive --slim-old-ckpts (the file sha256 does not)."""
    path = tmp_path / "ckpt_step000500.pt"
    lib.save_atomic(full_ckpt(FakeRoMa()), path)
    file_before = lib.sha256_file(path)
    w_before = lib.state_dict_sha256(torch.load(path, weights_only=True)["model"])
    assert lib.slim_checkpoint(path)
    ck = torch.load(path, weights_only=True)
    assert "optimizer" not in ck and "lr_scheduler" not in ck
    assert lib.sha256_file(path) != file_before
    assert lib.state_dict_sha256(ck["model"]) == w_before
    assert not lib.slim_checkpoint(path)  # nothing left to drop
    assert sorted(x.name for x in tmp_path.iterdir()) == ["ckpt_step000500.pt"]


def test_save_atomic_keeps_the_old_file_on_a_failed_write(tmp_path, monkeypatch):
    """Review finding 2: a crash mid-write must not leave a truncated ckpt."""
    path = tmp_path / "ckpt_step001000.pt"
    lib.save_atomic({"step": 1}, path)
    real_save = torch.save

    def dying_save(obj, f):
        Path(f).write_bytes(b"trunc")  # partial bytes, then the crash
        raise OSError("disk full")

    monkeypatch.setattr(torch, "save", dying_save)
    with pytest.raises(OSError, match="disk full"):
        lib.save_atomic({"step": 2}, path)
    monkeypatch.setattr(torch, "save", real_save)
    assert torch.load(path, weights_only=True) == {"step": 1}
    assert sorted(x.name for x in tmp_path.iterdir()) == [path.name]  # no .tmp left
    assert not list(tmp_path.glob("ckpt_step*.pt.tmp"))


def test_nonfinite_tensors_catches_poisoned_bn_stats():
    m = FakeRoMa()
    assert lib.nonfinite_tensors(m.named_buffers()) == []
    m.refiner_features[1].running_var[0] = float("nan")
    assert lib.nonfinite_tensors(m.named_buffers()) == ["refiner_features.1.running_var"]


def test_code_fingerprint_keys_and_sensitivity(tmp_path):
    (tmp_path / "pkg").mkdir()
    a = tmp_path / "pkg" / "a.py"
    a.write_text("x = 1\n")
    outside = tmp_path.parent / f"{tmp_path.name}_outside.json"
    outside.write_text("{}")
    try:
        fp = lib.code_fingerprint([a, tmp_path / "missing.json", outside], tmp_path)
        assert list(fp) == sorted(fp)
        assert fp["missing.json"] == "missing"
        assert fp["pkg/a.py"] == lib.sha256_file(a)
        assert fp[outside.name] == lib.sha256_file(outside)
        d = lib.fingerprint_digest(fp)
        a.write_text("x = 2\n")
        fp2 = lib.code_fingerprint([a, tmp_path / "missing.json", outside], tmp_path)
        assert lib.fingerprint_digest(fp2) != d
    finally:
        outside.unlink()


# probe layout (V2AsV1Matcher) through roma_v1_probe.pair_stats
def stats(warp_ab, ov_ab, warp_ba, ov_ba, v1_oob=True):
    from roma_v1_probe import pair_stats

    warp, cert = lib.v1_layout(warp_ab, ov_ab, warp_ba, ov_ba, v1_oob=v1_oob)
    return warp, cert, pair_stats(warp, cert)


def test_v1_layout_shapes_and_halves():
    H = W = 8
    g = grid(H, W)
    w_ab, w_ba = g + 0.01, g - 0.02
    ov = torch.ones(1, H, W, 1)  # v2's real overlap shape (1, H, W, 1)
    warp, cert = lib.v1_layout(w_ab, ov, w_ba, ov * 0.5, v1_oob=False)
    assert warp.shape == (1, H, 2 * W, 4) and cert.shape == (1, H, 2 * W)
    assert torch.allclose(warp[0, :, :W, :2], g[0]) and torch.allclose(warp[0, :, :W, 2:], w_ab[0])
    assert torch.allclose(warp[0, :, W:, :2], w_ba[0]) and torch.allclose(warp[0, :, W:, 2:], g[0])
    assert torch.all(cert[0, :, :W] == 1.0) and torch.all(cert[0, :, W:] == 0.5)


def test_identity_reads_zero_and_shift_reads_k():
    H = W = 8
    g, ov = grid(H, W), torch.ones(1, H, W, 1)
    _, _, s0 = stats(g, ov, g, ov)
    assert float(s0["disp_med_conf"]) == 0.0
    assert float(s0["disp_med_conf_ba"]) == 0.0
    k = 2 / W  # one coarse pixel
    _, _, s1 = stats(g + torch.tensor([k, 0.0]), ov, g - torch.tensor([k, 0.0]), ov)
    assert float(s1["disp_med_conf"]) == pytest.approx(k, abs=1e-6)
    assert float(s1["disp_med_conf_ba"]) == pytest.approx(k, abs=1e-6)


def test_v1_oob_zeroes_certainty_and_clamps_warp():
    """v1 match() drops pixels warped outside B; v2 match() keeps them. The
    right-most column shifted by one pixel leaves [-1, 1]."""
    H = W = 8
    g, ov = grid(H, W), torch.ones(1, H, W, 1)
    shifted = g + torch.tensor([2 / W, 0.0])
    warp, cert, s_on = stats(shifted, ov, g, ov, v1_oob=True)
    assert float(s_on["coverage_ab"]) == pytest.approx(7 / 8)
    assert torch.all(cert[0, :, W - 1] == 0.0)
    assert float(warp[..., 2:].abs().max()) <= 1.0
    _, cert_off, s_off = stats(shifted, ov, g, ov, v1_oob=False)
    assert float(s_off["coverage_ab"]) == pytest.approx(1.0)
    assert torch.all(cert_off == 1.0)
    # the confident-set median is the shift either way; the coverage differs
    assert float(s_on["disp_med_conf"]) == pytest.approx(float(s_off["disp_med_conf"]), abs=1e-6)


def test_v1_layout_does_not_mutate_inputs():
    H = W = 4
    w = grid(H, W) + 0.9
    ov = torch.ones(1, H, W, 1)
    w0, ov0 = w.clone(), ov.clone()
    lib.v1_layout(w, ov, w, ov, v1_oob=True)
    assert torch.equal(w, w0) and torch.equal(ov, ov0)


def test_normalized_grid_matches_v1_gt_grid():
    """Same pixel-centre convention as V1 get_gt_warp (x first)."""
    g = lib.normalized_grid(2, 4)
    assert torch.allclose(g[0, 0, :, 0], torch.tensor([-0.75, -0.25, 0.25, 0.75]))
    assert torch.allclose(g[0, :, 0, 1], torch.tensor([-0.5, 0.5]))
    assert isinstance(lib.v2_corresps(fake_preds()), OrderedDict)
