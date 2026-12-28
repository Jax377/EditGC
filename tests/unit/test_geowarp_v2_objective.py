"""Check the RoMa v2 objective on synthetic tensors.

The mathematical checks use synthetic ground truth. Tests of labels and training
also need get_gt_warp from the patched RoMa clone."""

# ruff: noqa: N802, N803, N806  (H, W, B, P, K: geometry names)
from __future__ import annotations

import math
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

REPO = Path(__file__).resolve().parents[2]


def _roma_v1_clone() -> Path | None:
    cands = []
    if os.environ.get("GCONBENCH_EXTERNAL_ROOT"):
        cands.append(Path(os.environ["GCONBENCH_EXTERNAL_ROOT"]) / "clones" / "roma_v1")
    cands.append(REPO / "external" / "clones" / "roma_v1")
    for c in cands:
        if (c / "romatch" / "losses" / "robust_loss.py").is_file():
            return c
    return None


CLONE = _roma_v1_clone()
if CLONE is not None:
    sys.path.insert(0, str(CLONE))
sys.path.insert(0, str(REPO / "scripts" / "training"))

import geowarp_v2_lib as lib  # noqa: E402
import geowarp_v2_objective as obj  # noqa: E402

IMG = 32  # stride-16 grid 2x2, matcher and refiner_4 8x8, refiner_2 16x16, refiner_1 32x32


# fixtures
def grid(h: int, w: int, b: int = 2) -> torch.Tensor:
    return lib.normalized_grid(h, w).expand(b, h, w, 2).clone()


def synthetic_gt(offset=(0.0, 0.0), prob: float = 1.0):
    """gt_fn: the GT warp is the grid (+ offset, normalised) with prob everywhere."""
    off = torch.tensor(offset)

    def fn(batch, h, w):
        b = batch["im_A_depth"].shape[0]
        return grid(h, w, b) + off, torch.full((b, h, w), prob)

    return fn


def identity_logits(b: int, h: int, w: int, peak: float = 10.0) -> torch.Tensor:
    """(b, h, w, h, w) attention logits peaked at the A patch's own B token."""
    t = torch.zeros(b, h * w, h * w)
    t[:, torch.arange(h * w), torch.arange(h * w)] = peak
    return t.reshape(b, h, w, h, w)


def make_preds(
    b: int = 2,
    img: int = IMG,
    *,
    offset=(0.0, 0.0),
    logit: float = 10.0,
    prec=(1.0, 0.0, 1.0),
    grad: bool = False,
) -> dict:
    """forward_train-shaped predictions: matcher warp/confidence at stride 4 plus the
    stride-16 attention logits; refiners 4/2/1 with 4-channel confidence (overlap logit,
    p00, p10, p11). Warps = grid + offset (normalised)."""
    off = torch.tensor(offset)
    h16 = img // 16
    m = {
        "warp_AB": grid(img // 4, img // 4, b) + off,
        "confidence_AB": torch.full((b, img // 4, img // 4, 1), logit),
        "attn_AB_logits": identity_logits(b, h16, h16),
    }
    preds = {"matcher": m}
    for s in (4, 2, 1):
        h = img // s
        conf = torch.empty(b, h, h, 4)
        conf[..., 0] = logit
        conf[..., 1:] = torch.tensor(prec)
        preds[f"refiner_{s}_AB"] = {"warp": grid(h, h, b) + off, "confidence": conf}
    if grad:
        for t in [m["warp_AB"], m["confidence_AB"], m["attn_AB_logits"]] + [
            preds[f"refiner_{s}_AB"][k] for s in (4, 2, 1) for k in ("warp", "confidence")
        ]:
            t.requires_grad_(True)
    return preds


def depth_batch(b: int = 2, img: int = IMG, t=(0.0, 0.0, 0.0), nomatch=None) -> dict:
    """Fronto-parallel plane at depth 1000 seen by two cameras that differ by the
    translation t (camera-1 frame). K is at the depth resolution with the principal
    point at the image centre (V1 get_gt_warp's pixel-centre convention). A shift of
    fx * t_x / z pixels moves every GT position by that much; depth 1000 keeps V1's
    +1e-4 projection epsilon (utils.py:423) far below the tolerances used here."""
    K = torch.tensor([[float(img), 0, img / 2], [0, float(img), img / 2], [0, 0, 1]])
    T = torch.eye(4)
    T[:3, 3] = torch.tensor(t)
    batch = {
        "im_A_depth": torch.full((b, img, img), 1000.0),
        "im_B_depth": torch.full((b, img, img), 1000.0),
        "T_1to2": T.expand(b, 4, 4).clone(),
        "K1": K.expand(b, 3, 3).clone(),
        "K2": K.expand(b, 3, 3).clone(),
    }
    if nomatch is not None:
        batch["nomatch_B"] = nomatch
    return batch


@pytest.fixture
def romatch_rl(monkeypatch):
    """romatch.losses.robust_loss with wandb logging silenced."""
    rl = pytest.importorskip("romatch.losses.robust_loss")
    monkeypatch.setattr(rl.wandb, "log", lambda *a, **k: None)
    return rl


def cfg(**kw) -> obj.ObjectiveCfg:
    return obj.ObjectiveCfg(loss_depth_read=kw.pop("loss_depth_read", "nearest"), **kw)


# warp term
def test_identity_pair_with_a_perfect_warp_gives_zero_warp_loss():
    o = obj.build_objective_v2(cfg(), gt_fn=synthetic_gt())
    loss, terms = o(make_preds(), depth_batch())
    for k in ("matcher_warp", "warp_4", "warp_2", "warp_1"):
        assert terms[k] == 0.0, k
    assert math.isfinite(loss.item())


def test_identity_pair_real_labels_give_zero_warp_loss(romatch_rl):
    """The same through V1 get_gt_warp: only the epsilon bias (< 1e-6) remains."""
    o = obj.build_objective_v2(cfg())
    _, terms = o(make_preds(), depth_batch())
    for k in ("matcher_warp", "warp_4", "warp_2", "warp_1"):
        assert terms[k] < 1e-6, (k, terms[k])
    # V1 marks the last row/column invalid at stride 1 (covisible check < w - 1 px)
    assert terms["valid_4"] == 2 * 8 * 8 and terms["valid_1"] < 2 * 32 * 32


def test_warp_term_knee_and_gradient_match_v1_form():
    """Charbonnier excess: value 0 at r = 0, knee c * stride, and the gradient of V1's
    printed form cs^a ((x / cs)^2 + 1)^(a / 2) (robust_loss.py:92)."""
    a, c, s = 0.5, 1e-3, 4
    cs = c * s
    x = torch.tensor([0.0, 1e-4, 4e-3, 0.05], dtype=torch.float64, requires_grad=True)
    mine = obj.charbonnier_excess(x * x, cs, a)
    v1 = cs**a * ((x / cs) ** 2 + 1) ** (a / 2)
    assert torch.allclose(mine, v1 - cs**a)
    g_mine = torch.autograd.grad(mine.sum(), x)[0]
    g_v1 = torch.autograd.grad(v1.sum(), x)[0]
    assert torch.allclose(g_mine, g_v1)
    # through the objective: a pure offset d (normalised) costs the excess at |d|
    d = 0.01
    o = obj.build_objective_v2(cfg(), gt_fn=synthetic_gt())
    _, terms = o(make_preds(offset=(d, 0.0)), depth_batch())
    for st, key in ((4, "matcher_warp"), (4, "warp_4"), (2, "warp_2"), (1, "warp_1")):
        want = obj.charbonnier_excess(torch.tensor(d * d, dtype=torch.float64), c * st, a)
        assert terms[key] == pytest.approx(float(want), rel=1e-5), key


# attention NLL
def test_attention_nll_is_minimal_with_the_logit_peak_at_the_true_token():
    b, h = 2, 3
    gt, prob = grid(h, h, b), torch.ones(b, h, h)
    at_true, _ = obj.attention_nll(identity_logits(b, h, h, peak=8.0), gt, prob)
    n = h * h
    assert float(at_true) == pytest.approx(-math.log(math.exp(8) / (math.exp(8) + n - 1)), rel=1e-4)
    # the same peak one token off (rolled along B's flattened token axis) costs more
    off = identity_logits(b, h, h, peak=8.0).reshape(b, h, h, n).roll(1, dims=-1)
    off_true, _ = obj.attention_nll(off.reshape(b, h, h, h, h), gt, prob)
    assert float(off_true) > float(at_true) + 7.0
    # and a sharper true peak drives it towards 0
    sharp, _ = obj.attention_nll(identity_logits(b, h, h, peak=40.0), gt, prob)
    assert float(sharp) < 1e-12


def test_attention_identity_target_is_the_own_patch_end_to_end(romatch_rl):
    """Identity labels from V1 get_gt_warp at the stride-16 grid: target = own index."""
    batch = depth_batch(img=64)
    gt, prob = obj.gt_labels(batch, 4, 4, "nearest")
    assert prob.min() == 1.0
    tgt = obj.nearest_token(gt, 4, 4)
    assert torch.equal(tgt, torch.arange(16).reshape(1, 4, 4).expand(2, 4, 4))


@pytest.mark.parametrize("kx, ky", [(1, 0), (0, 1), (2, 1), (-1, 0)])
def test_a_constant_gt_shift_moves_the_target_by_that_many_tokens(kx, ky):
    Hb, Wb, b = 4, 6, 1
    g = grid(Hb, Wb, b)
    shifted = g + torch.tensor((2.0 * kx / Wb, 2.0 * ky / Hb))
    base = obj.nearest_token(g, Hb, Wb)
    moved = obj.nearest_token(shifted, Hb, Wb)
    iy, ix = torch.meshgrid(torch.arange(Hb), torch.arange(Wb), indexing="ij")
    inside = ((ix + kx >= 0) & (ix + kx < Wb) & (iy + ky >= 0) & (iy + ky < Hb))[None]
    assert torch.equal(moved[inside], (base + ky * Wb + kx)[inside])


def test_a_camera_translation_of_one_token_moves_the_real_target_by_one(romatch_rl):
    """V1 get_gt_warp on a plane: t_x = 16 z / fx shifts every pixel 16 px = one token;
    covisible patches (not the last token column) target own index + 1. Same in y."""
    img, z = 64, 1000.0
    for t, step in (((16 * z / img, 0.0, 0.0), 1), ((0.0, 16 * z / img, 0.0), 4)):
        gt, prob = obj.gt_labels(depth_batch(img=img, t=t), 4, 4, "nearest")
        own = torch.arange(16).reshape(1, 4, 4).expand(2, 4, 4)
        valid = prob > 0.99
        assert int(valid.sum()) == 2 * 4 * 3  # one token row/column leaves the frame
        assert torch.equal(obj.nearest_token(gt, 4, 4)[valid], (own + step)[valid])


def test_nearest_token_equals_brute_force_argmin():
    """Per-axis cell lookup == v1 gm_cls_loss's argmin over token-centre distances."""
    g = torch.Generator().manual_seed(0)
    Hb, Wb = 5, 7
    x = torch.rand(1, 40, 3, 2, generator=g) * 2 - 1
    centres = lib.normalized_grid(Hb, Wb).reshape(-1, 2)
    brute = (x[..., None, :] - centres).norm(dim=-1).argmin(dim=-1)
    assert torch.equal(obj.nearest_token(x, Hb, Wb), brute)


def test_attention_nll_skips_non_covisible_patches():
    b, h = 1, 2
    logits = identity_logits(b, h, h, peak=5.0)
    logits[0, 0, 0] = 0.0  # patch (0, 0) has a flat distribution
    prob = torch.ones(b, h, h)
    prob[0, 0, 0] = 0.0
    val, n = obj.attention_nll(logits, grid(h, h, b), prob)
    assert n == 3
    full, _ = obj.attention_nll(identity_logits(b, h, h, peak=5.0), grid(h, h, b), prob)
    assert float(val) == pytest.approx(float(full))


# precision NLL
def test_precision_nll_equals_the_closed_form_on_a_hand_built_p():
    p00, p10, p11 = 2.0, 0.5, 1.0
    rx, ry = 0.3, -0.7
    want = (
        0.5 * (p00 * rx * rx + 2 * p10 * rx * ry + p11 * ry * ry)
        - 0.5 * math.log(p00 * p11 - p10 * p10)
        + math.log(2 * math.pi)
    )
    P = obj.prec_mat_from_prec_params(torch.tensor([[p00, p10, p11]]))
    assert float(obj.gaussian_nll_2d(torch.tensor([[rx, ry]]), P)[0]) == pytest.approx(want)
    # end to end: a constant offset of (rx, ry) PIXELS at the 32 px training resolution
    off = (rx * 2 / IMG, ry * 2 / IMG)
    o = obj.build_objective_v2(cfg(), gt_fn=synthetic_gt())
    _, terms = o(make_preds(offset=off, prec=(p00, p10, p11)), depth_batch())
    for s in (4, 2, 1):
        assert terms[f"prec_{s}"] == pytest.approx(want, rel=1e-5), s
        assert terms[f"prec_valid_{s}"] == 2 * (IMG // s) ** 2


def test_prec_layout_matches_romav2_when_importable():
    geometry = pytest.importorskip("romav2.geometry", reason="romav2 not in this venv")
    p = torch.randn(2, 3, 4, 3)
    assert torch.equal(obj.prec_mat_from_prec_params(p), geometry.prec_mat_from_prec_params(p))


def test_precision_nll_1d_limit_is_minimised_at_inverse_square_residual():
    """P = diag(p, q), r = (rx, 0): the NLL in p is 0.5 p rx^2 - 0.5 log p + const,
    minimised at p = 1 / rx^2 (zero derivative there, larger on a grid around it)."""
    rx = 0.4
    q = 3.0
    r = torch.tensor([rx, 0.0], dtype=torch.float64)
    p_star = 1 / rx**2
    p = torch.tensor(p_star, dtype=torch.float64, requires_grad=True)
    P = torch.stack([torch.stack([p, p * 0]), torch.stack([p * 0, p * 0 + q])])
    nll = obj.gaussian_nll_2d(r, P)
    (g,) = torch.autograd.grad(nll, p)
    assert abs(float(g)) < 1e-12
    ps = torch.linspace(0.2 * p_star, 5 * p_star, 801, dtype=torch.float64)
    Ps = torch.zeros(len(ps), 2, 2, dtype=torch.float64)
    Ps[:, 0, 0], Ps[:, 1, 1] = ps, q
    vals = obj.gaussian_nll_2d(r.expand(len(ps), 2), Ps)
    assert float(ps[vals.argmin()]) == pytest.approx(p_star, rel=1e-2)


@pytest.mark.parametrize("r_px, used", [(7.9, True), (8.0, False), (8.1, False)])
def test_the_8px_mask(r_px, used):
    off = (r_px * 2 / IMG, 0.0)
    o = obj.build_objective_v2(cfg(), gt_fn=synthetic_gt())
    _, terms = o(make_preds(offset=off), depth_batch())
    for s in (4, 2, 1):
        assert terms[f"prec_valid_{s}"] == (2 * (IMG // s) ** 2 if used else 0), s
        # the warp term does not have the 8 px gate
        assert terms[f"valid_{s}"] == 2 * (IMG // s) ** 2


def test_precision_residual_is_detached_and_p_gets_the_gradient():
    preds = make_preds(offset=(0.1, 0.0), grad=True)
    o = obj.build_objective_v2(cfg(), gt_fn=synthetic_gt())
    bd = o.breakdown(preds, depth_batch())
    w1 = preds["refiner_1_AB"]["warp"]
    c1 = preds["refiner_1_AB"]["confidence"]
    gw, gc = torch.autograd.grad(bd.raw["prec_1"], (w1, c1), allow_unused=True)
    assert gw is None or float(gw.abs().max()) == 0.0
    assert float(gc[..., 1:].abs().max()) > 0 and float(gc[..., 0].abs().max()) == 0.0


def test_non_positive_det_is_dropped_and_counted():
    preds = make_preds(prec=(1.0, 1.0, 1.0))  # det = 1 - 1 = 0 everywhere
    preds["refiner_2_AB"]["confidence"][..., 1:] = torch.tensor((1.0, 0.0, 1.0))
    o = obj.build_objective_v2(cfg(), gt_fn=synthetic_gt())
    loss, terms = o(preds, depth_batch())
    assert terms["prec_valid_4"] == 0 and terms["prec_bad_det_4"] == 2 * 8 * 8
    assert terms["prec_valid_2"] == 2 * 16 * 16 and terms["prec_bad_det_2"] == 0
    assert math.isfinite(loss.item())


# overlap and nomatch_B
def test_nomatch_B_drives_every_overlap_target_to_zero(romatch_rl):
    nm = torch.ones(2, IMG, IMG)
    batch = depth_batch(nomatch=nm)
    for h in (2, 8, 16, 32):
        assert float(obj.gt_labels(batch, h, h, "nearest")[1].max()) == 0.0, h
    o = obj.build_objective_v2(cfg())
    _, sure_no = o(make_preds(logit=-30.0), batch)
    _, sure_yes = o(make_preds(logit=30.0), batch)
    for k in ("matcher_overlap", "overlap_4", "overlap_2", "overlap_1"):
        assert sure_no[k] < 1e-9 and sure_yes[k] > 29.0, k
    # and nothing without a counterpart is regressed or attended
    for k in ("attn_valid", "matcher_valid", "valid_4", "valid_2", "valid_1", "prec_valid_1"):
        assert sure_no[k] == 0, k


def test_nomatch_B_zeroes_only_where_b_has_no_counterpart(romatch_rl):
    nm = torch.zeros(2, IMG, IMG)
    nm[:, :, : IMG // 2] = 1.0  # left half of B destroyed: identity -> left half of A
    _, prob = obj.gt_labels(depth_batch(nomatch=nm), 8, 8, "nearest")
    assert float(prob[..., :4].max()) == 0.0 and float(prob[..., 4:].min()) == 1.0


# the total and its terms
def test_every_term_is_returned_and_the_total_is_their_weighted_sum():
    o = obj.build_objective_v2(cfg(), gt_fn=synthetic_gt())
    preds = make_preds(offset=(0.02, -0.01), logit=0.3, prec=(2.0, 0.1, 1.5))
    preds["matcher"]["attn_AB_logits"] = torch.randn(2, 2, 2, 2, 2)
    loss, terms = o(preds, depth_batch())
    w = cfg().weights()
    assert set(w) <= set(terms)
    assert sorted(k for fam in obj.FAMILIES.values() for k in fam) == sorted(w)
    assert terms["total"] == pytest.approx(sum(w[k] * terms[k] for k in w), rel=1e-6)
    assert w["attn_nll"] == 1.0 and w["matcher_overlap"] == 0.01 and w["prec_1"] == 1e-3
    assert loss.item() == pytest.approx(terms["total"])


def test_zero_attention_weight_logs_the_nll_but_leaves_it_out():
    preds = make_preds(grad=True)
    preds["matcher"]["attn_AB_logits"] = torch.randn(2, 2, 2, 2, 2, requires_grad=True)
    o = obj.build_objective_v2(cfg(attn_weight=0.0), gt_fn=synthetic_gt())
    loss, terms = o(preds, depth_batch())
    assert terms["attn_nll"] > 0
    with_attn, _ = obj.build_objective_v2(cfg(), gt_fn=synthetic_gt())(preds, depth_batch())
    assert float(with_attn) == pytest.approx(float(loss) + terms["attn_nll"], rel=1e-6)


def test_matcher_terms_reach_only_matcher_outputs():
    """No previous-scale coupling: each stride's terms see only that stride's outputs."""
    preds = make_preds(offset=(0.03, 0.0), logit=0.5, prec=(2.0, 0.2, 1.0), grad=True)
    preds["matcher"]["attn_AB_logits"] = torch.randn(2, 2, 2, 2, 2, requires_grad=True)
    bd = obj.build_objective_v2(cfg(), gt_fn=synthetic_gt()).breakdown(preds, depth_batch())
    r4 = preds["refiner_4_AB"]["warp"]
    mw = preds["matcher"]["warp_AB"]
    g = torch.autograd.grad(bd.family("refiner_warp"), (mw, r4), allow_unused=True)
    assert g[0] is None and float(g[1].abs().max()) > 0


def test_cfg_from_args():
    with pytest.raises(AttributeError, match="loss_depth_read"):
        obj.ObjectiveCfg.from_args(SimpleNamespace(attn_weight=1.0))
    c = obj.ObjectiveCfg.from_args(SimpleNamespace(loss_depth_read="bilinear", attn_weight=0.0))
    assert c.loss_depth_read == "bilinear" and c.attn_weight == 0.0 and c.c == 1e-3
    c = obj.ObjectiveCfg.from_args(SimpleNamespace(loss_depth_read="nearest"), attn_weight=1.0)
    assert c.attn_weight == 1.0
    with pytest.raises(TypeError, match="unknown"):
        obj.ObjectiveCfg.from_args(SimpleNamespace(loss_depth_read="nearest"), knee=1)


# opt-in wrong variants for F2's negative controls
# The default TermVariant is the objective itself
def random_preds(seed: int = 0, b: int = 2, img: int = IMG, grad: bool = True) -> dict:
    """make_preds with per-pixel random warp offsets (|r| below 2 px at img), random
    overlap and attention logits and a random positive definite precision field."""
    g = torch.Generator().manual_seed(seed)
    preds = make_preds(b, img)
    m = preds["matcher"]
    m["warp_AB"] = m["warp_AB"] + (torch.rand(m["warp_AB"].shape, generator=g) - 0.5) * 2 / img
    m["confidence_AB"] = torch.randn(m["confidence_AB"].shape, generator=g)
    m["attn_AB_logits"] = 3 * torch.randn(m["attn_AB_logits"].shape, generator=g)
    for s in (4, 2, 1):
        r = preds[f"refiner_{s}_AB"]
        r["warp"] = r["warp"] + (torch.rand(r["warp"].shape, generator=g) - 0.5) * 2 / img
        c = r["confidence"]
        c[..., 0] = torch.randn(c.shape[:-1], generator=g)
        c[..., 1] = 0.5 + torch.rand(c.shape[:-1], generator=g)
        c[..., 2] = 0.2 * (torch.rand(c.shape[:-1], generator=g) - 0.5)
        c[..., 3] = 0.5 + torch.rand(c.shape[:-1], generator=g)
    if grad:
        for t in [m["warp_AB"], m["confidence_AB"], m["attn_AB_logits"]] + [
            preds[f"refiner_{s}_AB"][k] for s in (4, 2, 1) for k in ("warp", "confidence")
        ]:
            t.requires_grad_(True)
    return preds


def _leaves(preds: dict) -> list[torch.Tensor]:
    m = preds["matcher"]
    out = [m["warp_AB"], m["confidence_AB"], m["attn_AB_logits"]]
    return out + [preds[f"refiner_{s}_AB"][k] for s in (4, 2, 1) for k in ("warp", "confidence")]


def _grads(term: torch.Tensor, preds: dict) -> list:
    return torch.autograd.grad(term, _leaves(preds), retain_graph=True, allow_unused=True)


def _same(a, b) -> bool:
    return (a is None and b is None) or (a is not None and b is not None and torch.equal(a, b))


def test_default_variant_is_bit_identical_to_the_objective_formulas():
    """No variant, the explicit default TermVariant() and today's formulas written out
    (precision_term at (W / 2, H / 2), cross-entropy to nearest_token) agree bit for bit,
    values and gradients, on random predictions and a non-trivial synthetic GT."""
    batch = depth_batch()
    gt_fn = synthetic_gt(offset=(0.01, -0.02))
    preds = random_preds(seed=1)
    plain = obj.build_objective_v2(cfg(), gt_fn=gt_fn).breakdown(preds, batch)
    explicit = obj.build_objective_v2(cfg(), gt_fn=gt_fn, variant=obj.TermVariant())
    explicit = explicit.breakdown(preds, batch)
    assert plain.raw.keys() == explicit.raw.keys() and plain.counts == explicit.counts
    for k in plain.raw:
        assert torch.equal(plain.raw[k], explicit.raw[k]), k
        gp, ge = _grads(plain.raw[k], preds), _grads(explicit.raw[k], preds)
        assert all(_same(a, b) for a, b in zip(gp, ge, strict=True)), k
    # today's formulas, written out
    px = torch.tensor((IMG / 2, IMG / 2))
    for s in (4, 2, 1):
        r = preds[f"refiner_{s}_AB"]
        g, p = gt_fn(batch, IMG // s, IMG // s)
        want, n, _ = obj.precision_term(r["warp"], r["confidence"], g, p, px, 8.0)
        assert torch.equal(plain.raw[f"prec_{s}"], want) and plain.counts[f"prec_valid_{s}"] == n
    logits = preds["matcher"]["attn_AB_logits"]
    g, p = gt_fn(batch, 2, 2)
    mask = (p > obj.PROB_VALID).reshape(-1)
    rows = logits.reshape(-1, 4)[mask].float()
    want = torch.nn.functional.cross_entropy(rows, obj.nearest_token(g, 2, 2).reshape(-1)[mask])
    assert torch.equal(plain.raw["attn_nll"], want)


def _d2_from_prec_term(value: float, P) -> float:
    """Invert the constant-residual NLL 0.5 d2 - 0.5 log det P + log 2 pi for d2."""
    p00, p10, p11 = P
    return 2 * (value + 0.5 * math.log(p00 * p11 - p10 * p10) - math.log(2 * math.pi))


@pytest.mark.parametrize(
    "variant, factor",
    [
        ({"prec_unit": 2.0}, {4: 4.0, 2: 4.0, 1: 4.0}),
        ({"prec_unit": 0.5}, {4: 0.25, 2: 0.25, 1: 0.25}),
        ({"prec_per_grid": True}, {4: 1 / 16, 2: 1 / 4, 1: 1.0}),
    ],
)
def test_precision_unit_variants_scale_d2(variant, factor):
    """x2 residual unit multiplies d2 by 4, x0.5 by 1/4; the per-grid unit (r / s)
    divides it by s^2 at strides 4 and 2 and leaves stride 1 unchanged."""
    P = (2.0, 0.5, 1.0)
    off = (1.5 * 2 / IMG, -1.0 * 2 / IMG)  # (1.5, -1.0) px: inside every variant's mask
    preds = make_preds(offset=off, prec=P)
    batch = depth_batch()
    base = obj.build_objective_v2(cfg(), gt_fn=synthetic_gt()).breakdown(preds, batch)
    var = obj.build_objective_v2(cfg(), gt_fn=synthetic_gt(), variant=obj.TermVariant(**variant))
    var = var.breakdown(preds, batch)
    d2 = 2.0 * 1.5**2 + 2 * 0.5 * 1.5 * -1.0 + 1.0 * 1.0
    for s in (4, 2, 1):
        assert _d2_from_prec_term(float(base.raw[f"prec_{s}"]), P) == pytest.approx(d2, rel=1e-5)
        got = _d2_from_prec_term(float(var.raw[f"prec_{s}"]), P)
        assert got == pytest.approx(factor[s] * d2, rel=1e-5), s
        assert (
            var.counts[f"prec_valid_{s}"] == base.counts[f"prec_valid_{s}"] == 2 * (IMG // s) ** 2
        )
    # only the precision family changes
    for k in base.raw:
        if not k.startswith("prec_"):
            assert torch.equal(base.raw[k], var.raw[k]), k


@pytest.mark.parametrize(
    "variant, r_px, used",
    [
        # the 8 px mask is read in each variant's own unit: |k r| < 8, or |r / s| < 8
        ({}, 5.0, {4: True, 2: True, 1: True}),
        ({"prec_unit": 2.0}, 5.0, {4: False, 2: False, 1: False}),  # 10 in its unit
        ({"prec_unit": 2.0}, 3.9, {4: True, 2: True, 1: True}),
        ({}, 10.0, {4: False, 2: False, 1: False}),
        ({"prec_unit": 0.5}, 10.0, {4: True, 2: True, 1: True}),  # 5 in its unit
        ({"prec_unit": 0.5}, 16.0, {4: False, 2: False, 1: False}),
        ({"prec_per_grid": True}, 12.0, {4: True, 2: True, 1: False}),  # 3, 6, 12
        ({"prec_per_grid": True}, 20.0, {4: True, 2: False, 1: False}),  # 5, 10, 20
    ],
)
def test_precision_variant_mask_is_in_the_variants_own_unit(variant, r_px, used):
    img = 128  # room for a 20 px offset
    off = (r_px * 2 / img, 0.0)
    o = obj.build_objective_v2(cfg(), gt_fn=synthetic_gt(), variant=obj.TermVariant(**variant))
    _, terms = o(make_preds(img=img, offset=off), depth_batch(img=img))
    for s in (4, 2, 1):
        assert terms[f"prec_valid_{s}"] == (2 * (img // s) ** 2 if used[s] else 0), s


def _brute_nearest(x: torch.Tensor, Hb: int, Wb: int) -> torch.Tensor:
    centres = lib.normalized_grid(Hb, Wb).reshape(-1, 2)
    return (x[..., None, :] - centres).norm(dim=-1).argmin(dim=-1)


@pytest.mark.parametrize("Hb, Wb", [(6, 6), (5, 7), (7, 5)])
def test_transposed_target_is_the_token_nearest_the_swapped_point(Hb, Wb):
    """target = nearest token to the transposed coordinate pair (y, x), brute force;
    on a square grid that is the nearest token with row and column swapped."""
    g = torch.Generator().manual_seed(3)
    x = torch.rand(2, 9, 4, 2, generator=g) * 2 - 1
    got = obj.attention_target(x, Hb, Wb, "transposed")
    assert torch.equal(got, _brute_nearest(x.flip(-1), Hb, Wb))
    if Hb == Wb:
        near = _brute_nearest(x, Hb, Wb)
        assert torch.equal(got, (near % Wb) * Wb + near // Wb)
        assert bool((got != near).any())


@pytest.mark.parametrize("Hb, Wb", [(6, 6), (5, 7)])
def test_shifted_target_moves_one_token_in_x_clamped_at_the_border(Hb, Wb):
    g = torch.Generator().manual_seed(4)
    x = torch.rand(2, 50, 3, 2, generator=g) * 2 - 1
    near = _brute_nearest(x, Hb, Wb)
    last = near % Wb == Wb - 1
    assert bool(last.any()) and bool((~last).any())
    got = obj.attention_target(x, Hb, Wb, "shift_x")
    assert torch.equal(got[~last], near[~last] + 1)
    assert torch.equal(got[last], near[last])


def test_attention_target_default_is_nearest_token():
    g = torch.Generator().manual_seed(5)
    x = torch.rand(1, 20, 3, 2, generator=g) * 2 - 1
    assert torch.equal(obj.attention_target(x, 5, 7), obj.nearest_token(x, 5, 7))


@pytest.mark.parametrize("mode", ["transposed", "shift_x"])
def test_attention_variant_changes_only_the_attention_term(mode):
    batch = depth_batch(img=64)
    preds = random_preds(seed=2, img=64, grad=False)
    gt_fn = synthetic_gt(offset=(0.03, -0.05))
    base = obj.build_objective_v2(cfg(), gt_fn=gt_fn).breakdown(preds, batch)
    o = obj.build_objective_v2(cfg(), gt_fn=gt_fn, variant=obj.TermVariant(attn_target=mode))
    var = o.breakdown(preds, batch)
    logits = preds["matcher"]["attn_AB_logits"]
    g, _ = gt_fn(batch, 4, 4)
    want = torch.nn.functional.cross_entropy(
        logits.reshape(-1, 16).float(), obj.attention_target(g, 4, 4, mode).reshape(-1)
    )
    assert torch.equal(var.raw["attn_nll"], want)
    assert not torch.equal(var.raw["attn_nll"], base.raw["attn_nll"])
    for k in base.raw:
        if k != "attn_nll":
            assert torch.equal(base.raw[k], var.raw[k]), k


def test_term_variant_rejects_unknown_settings():
    with pytest.raises(ValueError, match="attn_target"):
        obj.TermVariant(attn_target="diagonal")
    for bad in (0.0, -1.0, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="prec_unit"):
            obj.TermVariant(prec_unit=bad)
    assert obj.TermVariant().is_default and not obj.TermVariant(prec_unit=2.0).is_default


# the shared label function and today's objective
def test_both_objectives_build_labels_with_the_same_function_and_mode(romatch_rl, monkeypatch):
    if CLONE is None:
        pytest.skip("patched romatch clone not found")
    v1 = pytest.importorskip("train_geowarp", reason="trainer needs the patched RoMa clone")
    calls = []
    real = romatch_rl.get_gt_warp

    def spy(*a, **k):
        calls.append((k["H"], k["W"], k["depth_interpolation_mode"]))
        return real(*a, **k)

    monkeypatch.setattr(romatch_rl, "get_gt_warp", spy)
    for mode in ("nearest", "bilinear"):
        calls.clear()
        c = cfg(loss_depth_read=mode)
        obj.build_objective_v2(c)(make_preds(), depth_batch())
        rebuilt = list(calls)
        calls.clear()
        obj.build_objective_current(c)(make_preds(), depth_batch())
        current = list(calls)
        assert {m for *_, m in rebuilt} == {m for *_, m in current} == {mode}
        assert [hw[:2] for hw in rebuilt] == [(2, 2), (8, 8), (16, 16), (32, 32)]
        assert [hw[:2] for hw in current] == [(8, 8), (8, 8), (16, 16), (32, 32)]
    assert v1.build_objective is not None


@pytest.mark.parametrize("mode", ["nearest", "bilinear"])
def test_current_objective_is_bit_identical_to_the_trainers(romatch_rl, mode):
    if CLONE is None:
        pytest.skip("patched romatch clone not found")
    v1 = pytest.importorskip("train_geowarp", reason="trainer needs the patched RoMa clone")
    nm = torch.zeros(2, IMG, IMG)
    nm[:, 5:20, 7:15] = 1.0
    batch = depth_batch(t=(3.0, -2.0, 1.0), nomatch=nm)
    trainer = v1.build_objective(SimpleNamespace(loss_depth_read=mode))
    current = obj.build_objective_current(cfg(loss_depth_read=mode))

    def run(fn):
        torch.manual_seed(0)
        preds = make_preds(offset=(0.004, -0.002), logit=0.7, grad=True)
        loss = fn(preds)
        leaves = [preds["matcher"]["warp_AB"], preds["refiner_1_AB"]["warp"]]
        return loss, torch.autograd.grad(loss, leaves)

    want, g_want = run(lambda p: trainer(lib.v2_corresps(p), batch))
    got_terms = {}

    def cur(p):
        loss, terms = current(p, batch)
        got_terms.update(terms)
        return loss

    got, g_got = run(cur)
    assert torch.equal(got, want)
    assert all(torch.equal(a, b) for a, b in zip(g_got, g_want, strict=True))
    assert got_terms["total"] == float(want)
    for s in (16, 4, 2, 1):
        assert f"delta_regression_loss_{s}" in got_terms
        assert f"delta_certainty_loss_{s}" in got_terms


def test_wandb_tap_is_removed_after_the_call(romatch_rl):
    if CLONE is None:
        pytest.skip("patched romatch clone not found")
    pytest.importorskip("train_geowarp", reason="trainer needs the patched RoMa clone")
    current = obj.build_objective_current(cfg())
    g = type(current.losses).forward.__globals__
    before = g["wandb"]
    current(make_preds(), depth_batch())
    assert g["wandb"] is before
