"""RoMa v2 training objective reconstructed from arXiv 2511.15706v3 (P1).

The authors did not release their training code with the model. The implementation
below spells out the assumptions used for the reconstruction. RV2 refers to the
romav2 2.0.1 wheel and V1 to the patched romatch checkout.

Interface:
  build_objective_v2(cfg)      -> obj, obj(preds, batch) -> (loss, terms)
  build_objective_current(cfg) -> the same interface around the previous objective
                                  (geowarp_v2_lib.v2_corresps + the patched RobustLosses
                                  that train_geowarp.build_objective builds)
`preds` is geowarp_v2_lib.forward_train's output, `batch` the dict the trainer passes to
its objective today. `cfg` is an ObjectiveCfg (ObjectiveCfg.from_args(trainer args)).

The rebuilt total, one direction (A to B) per item:

  L = attn_weight * attn_nll                                      (P1 Eq. 2)
      + matcher_warp + matcher_overlap_weight * matcher_overlap   (P1 Eq. 2)
      + sum_{s in 4, 2, 1} [ warp_s + overlap_weight * overlap_s
                             + prec_weight * prec_s ]             (P1 Eq. 5)

  attn_nll      cross-entropy of the softmax over B's stride-16 tokens
                (preds["matcher"]["attn_AB_logits"], (B, H/16, W/16, H/16, W/16), RV2
                matcher.py:36-46) to the token whose centre is nearest the GT warp at the
                A patch centre; covisible patches only (GT prob 1, nomatch_B applied);
                mean over valid patches.
  matcher_warp  Charbonnier (alpha 0.5, knee c * 4) on the stride-4 DPT warp
                (preds["matcher"]["warp_AB"]), over GT prob 1.
  matcher_overlap  BCE on the matcher logit (confidence_AB[..., 0]) against GT prob.
  warp_s        Charbonnier (alpha 0.5, knee c * s, c = 1e-3) on refiner_s's warp,
                residual in normalised units, over GT prob 1.
  overlap_s     BCE on the cumulative logit refiner_s confidence[..., 0] (RV2
                refiner.py:212-218: the detached previous logit plus this stride's delta).
  prec_s        Gaussian NLL 0.5 r^T P r - 0.5 log det P + log 2 pi (P1 Eq. 4), r =
                detach(warp_s - GT) in PIXELS of the training resolution, P the
                cumulative 2x2 precision from confidence[..., 1:4] = (p00, p10, p11)
                (RV2 refiner.py:200-218, geometry.py:168-174), over GT prob 1 and
                |r| < 8 px.

Charbonnier: the printed form (c s)^a ((|r| / (c s))^2 + 1)^(a/2) has the value (c s)^a
at r = 0. The terms here subtract that constant, so a perfect warp logs 0; the gradient
is the printed form's exactly.

Assumptions: matcher overlap weight 0.01 (P1 v3 prints
0.1, v1/v2 and RoMa's code 0.01); c = 1e-3; warp residual in normalised units; matcher
stride 4; attention target = nearest token, covisible patches, mean; L_prec residual in
pixels at the training resolution (verified in the code below); mean reduction per term
and stride; GT computed on each stride's own grid (V1 get_gt_warp(H=h, W=w)); no
previous-scale gate (V1's local_dist gate is NOT applied); one direction per item.
GeoWarp addition: the nomatch_B overlap target (0 where B has no counterpart) in every
overlap term and every regression mask, built by the same lines as the patched
RobustLosses (V1 robust_loss.py:138-149).

Ground truth for both objectives comes from V1 get_gt_warp, looked up at call time on the
romatch.losses.robust_loss module (the object RobustLosses itself calls), with the
trainer's --loss-depth-read mode; the epsilon rescale (label_fixes.EpsilonRescale) and
the nomatch_B mask resize arrive inside the batch, so nothing here depends on them.

Precision unit, verified against RV2 2.0.1:
  * refiner.py:202 builds l00 = softplus(.) + 1e-6 with the comment "this is in pixels";
  * the refiner adds its delta to the BILINEARLY UPSAMPLED previous entries without any
    rescaling (refiner.py:212-218, romav2.py:41-58), so one unit serves every stride: a
    per-grid-pixel unit would need a factor 1/4 per x2 upsampling;
  * RoMaV2.prec_map_coordinates (romav2.py:463-471) maps precision from the input grid
    (H_in, W_in) to an output grid by (in / out)^2, i.e. P is in pixels of the image the
    stage ran on, and romav2.py:211-214 zeroes the stride-4 precision before the hr pass
    because the lr-pass values are in lr pixels.
  So r is converted with (W / 2, H / 2), (H, W) = the stride-1 grid = the training
  resolution, at every stride. P's index order is (x, y), the warp's channel order.

Deliberately wrong variants (TermVariant, opt-in, default = the objective above), for
the negative controls of fidelity gate F2: the precision residual in another unit (r times prec_unit, or r /
s at stride s with prec_per_grid; the 8 px mask is read in that unit, as the objective
reads it in its own) and the attention target transposed or shifted by one token in x
(attention_target). Training never sets them.
"""

# ruff: noqa: N803, N806  (H, W, B, P: romav2's own names)
from __future__ import annotations

import math
from collections.abc import Callable, Mapping
from contextlib import contextmanager
from dataclasses import dataclass, fields, replace
from types import SimpleNamespace

import geowarp_v2_lib as lib  # torch-only at import
import torch
import torch.nn.functional as F  # noqa: N812

REFINER_STRIDES = (4, 2, 1)
MATCHER_STRIDE = 4  # DPT head down_ratio 4 (RV2 matcher.py:114)
ATTN_STRIDE = 16  # DINOv3 patch size: the matcher's token grid
LOG_2PI = math.log(2.0 * math.pi)
PROB_VALID = 0.99  # V1's regression mask (robust_loss.py:91); GT prob is 0 or 1
ATTN_TARGETS = ("nearest", "transposed", "shift_x")  # attention_target modes

# Weighted term families: the total is the sum over families of sum(weight * raw).
# F2 reports R per family; tests pin that the families partition the terms.
FAMILIES: dict[str, tuple[str, ...]] = {
    "attn_nll": ("attn_nll",),
    "matcher_warp": ("matcher_warp",),
    "matcher_overlap": ("matcher_overlap",),
    "refiner_warp": tuple(f"warp_{s}" for s in REFINER_STRIDES),
    "refiner_overlap": tuple(f"overlap_{s}" for s in REFINER_STRIDES),
    "refiner_prec": tuple(f"prec_{s}" for s in REFINER_STRIDES),
}


@dataclass(frozen=True)
class ObjectiveCfg:
    """What both objectives need. loss_depth_read is get_gt_warp's depth read (the
    trainer's --loss-depth-read); the rest are the rebuilt objective's weights and
    thresholds (note section 1 and 5). The current objective reads loss_depth_read only."""

    loss_depth_read: str
    attn_weight: float = 1.0
    alpha: float = 0.5
    c: float = 1e-3
    matcher_overlap_weight: float = 0.01
    overlap_weight: float = 0.01
    prec_weight: float = 1e-3
    prec_max_px: float = 8.0

    @classmethod
    def from_args(cls, args, **overrides) -> ObjectiveCfg:
        """From trainer args (argparse Namespace): loss_depth_read is required (no
        silent label default), attn_weight is taken when the args carry it, every other
        field keeps its default unless given in `overrides`."""
        if not hasattr(args, "loss_depth_read"):
            raise AttributeError("trainer args lack loss_depth_read (--loss-depth-read)")
        kw = {"loss_depth_read": args.loss_depth_read}
        if hasattr(args, "attn_weight"):
            kw["attn_weight"] = float(args.attn_weight)
        known = {f.name for f in fields(cls)}
        bad = set(overrides) - known
        if bad:
            raise TypeError(f"unknown ObjectiveCfg fields {sorted(bad)}")
        return replace(cls(**kw), **overrides)

    def weights(self) -> dict[str, float]:
        """Weight of every raw term in the total."""
        w = {
            "attn_nll": self.attn_weight,
            "matcher_warp": 1.0,
            "matcher_overlap": self.matcher_overlap_weight,
        }
        for s in REFINER_STRIDES:
            w[f"warp_{s}"] = 1.0
            w[f"overlap_{s}"] = self.overlap_weight
            w[f"prec_{s}"] = self.prec_weight
        return w


# ---- ground truth (shared by both objectives) -----------------------------------
def gt_labels(batch: Mapping, h: int, w: int, depth_read: str) -> tuple[torch.Tensor, torch.Tensor]:
    """(gt_warp (B, h, w, 2) float32, gt_prob (B, h, w) float32 in {0, 1}) on the
    (h, w) grid of A pixel centres, exactly as the patched RobustLosses builds x2 and
    prob for one scale before its gate (V1 robust_loss.py:126-151): get_gt_warp with
    the depth read mode, then nomatch_B sampled nearest at the GT position zeroes prob.
    get_gt_warp is looked up on romatch.losses.robust_loss at call time, so it is the
    very function RobustLosses calls (and a test spy sees both)."""
    import romatch.losses.robust_loss as rl

    gt_warp, gt_prob = rl.get_gt_warp(
        batch["im_A_depth"],
        batch["im_B_depth"],
        batch["T_1to2"],
        batch["K1"],
        batch["K2"],
        depth_interpolation_mode=depth_read,
        H=h,
        W=w,
    )
    if "nomatch_B" in batch:
        nm = F.grid_sample(
            batch["nomatch_B"][:, None].float().to(gt_warp.device),
            gt_warp[..., :2].float(),
            mode="nearest",
            align_corners=False,
        )[:, 0]
        gt_prob = gt_prob * (1 - nm)
    return gt_warp.float(), gt_prob


GtFn = Callable[[Mapping, int, int], tuple[torch.Tensor, torch.Tensor]]


# ---- the terms (pure torch) -----------------------------------------------------
def charbonnier_excess(sq_norm: torch.Tensor, cs: float, alpha: float) -> torch.Tensor:
    """(cs)^a ((|r|^2 / cs^2 + 1)^(a/2) - 1): the printed Charbonnier minus its value
    at r = 0. Same gradient as V1 regression_loss's form (robust_loss.py:92)."""
    return cs**alpha * ((sq_norm / cs**2 + 1.0) ** (alpha / 2) - 1.0)


def warp_term(
    warp: torch.Tensor, gt: torch.Tensor, prob: torch.Tensor, cs: float, alpha: float
) -> tuple[torch.Tensor, int]:
    """Mean Charbonnier excess over GT prob 1, residual in normalised units. The residual
    is masked BEFORE the nonlinearity, so non-finite labels outside the mask cannot reach
    the gradient. Returns (value, number of pixels)."""
    mask = prob > PROB_VALID
    n = int(mask.sum())
    if n == 0:
        return warp.new_zeros((), dtype=torch.float32), 0
    d = warp.float()[mask] - gt[mask]
    return charbonnier_excess((d * d).sum(-1), cs, alpha).mean(), n


def overlap_term(logit: torch.Tensor, prob: torch.Tensor) -> torch.Tensor:
    """Pixel-wise BCE on the overlap logit, mean over every pixel (V1 robust_loss.py:88)."""
    return F.binary_cross_entropy_with_logits(logit.float(), prob)


def nearest_token(x: torch.Tensor, Hb: int, Wb: int) -> torch.Tensor:
    """Index (row-major, y * Wb + x, the order of RV2 matcher.py:36-38's reshape) of the
    B token whose centre is nearest to the normalised point x (..., 2) = (x, y). Token
    centres are RV2 get_normalized_grid(B, Hb, Wb): -1 + (2j + 1) / Wb. On a rectangular
    lattice the Euclidean-nearest centre is the per-axis nearest, i.e. the cell that
    contains x: floor((x + 1) Wb / 2), clamped to the grid."""
    ix = torch.floor((x[..., 0].double() + 1) * Wb / 2).clamp(0, Wb - 1).long()
    iy = torch.floor((x[..., 1].double() + 1) * Hb / 2).clamp(0, Hb - 1).long()
    return iy * Wb + ix


def attention_target(x: torch.Tensor, Hb: int, Wb: int, mode: str = "nearest") -> torch.Tensor:
    """The attention NLL's target token index for the normalised GT point x (..., 2).
    "nearest" (the objective): nearest_token(x). The F2 negative controls:
    "transposed" = the token nearest the transposed coordinate pair (y, x), on a square
    grid exactly the nearest token with row and column swapped, on a rectangular one
    clamped to the grid by nearest_token; "shift_x" = the nearest token moved one token
    in +x, clamped at the last column."""
    if mode == "nearest":
        return nearest_token(x, Hb, Wb)
    if mode == "transposed":
        return nearest_token(x.flip(-1), Hb, Wb)
    if mode == "shift_x":
        idx = nearest_token(x, Hb, Wb)
        return idx + (idx % Wb < Wb - 1).long()
    raise ValueError(f"attention target {mode!r} not in {ATTN_TARGETS}")


def attention_nll(
    logits: torch.Tensor, gt: torch.Tensor, prob: torch.Tensor, target: str = "nearest"
) -> tuple[torch.Tensor, int]:
    """Cross-entropy of softmax over B's tokens towards attention_target(gt, mode=target)
    (default nearest_token(gt)) per A patch, mean over patches with GT prob 1. logits
    (B, Ha, Wa, Hb, Wb); gt (B, Ha, Wa, 2) and prob (B, Ha, Wa) on the A token grid
    (patch centres)."""
    B, Ha, Wa, Hb, Wb = logits.shape
    if gt.shape[:3] != (B, Ha, Wa) or prob.shape != (B, Ha, Wa):
        raise ValueError(f"GT {tuple(gt.shape)} / {tuple(prob.shape)} vs logits {logits.shape}")
    mask = (prob > PROB_VALID).reshape(-1)
    n = int(mask.sum())
    if n == 0:
        return logits.new_zeros((), dtype=torch.float32), 0
    rows = logits.reshape(B * Ha * Wa, Hb * Wb)[mask].float()
    idx = attention_target(gt, Hb, Wb, target).reshape(-1)[mask]
    return F.cross_entropy(rows, idx), n


def prec_mat_from_prec_params(p: torch.Tensor) -> torch.Tensor:
    """(..., 3) = (p00, p10, p11) -> symmetric (..., 2, 2), the layout of RV2
    geometry.py:168-174 (P[0,0] = p00, P[1,0] = P[0,1] = p10, P[1,1] = p11)."""
    P = p.new_zeros(*p.shape[:-1], 2, 2)
    P[..., 0, 0] = p[..., 0]
    P[..., 1, 0] = p[..., 1]
    P[..., 0, 1] = p[..., 1]
    P[..., 1, 1] = p[..., 2]
    return P


def det2(P: torch.Tensor) -> torch.Tensor:
    """det of (..., 2, 2) in float64. The products of float32 entries are exact in
    float64, so p00 p11 - p10^2 adds no cancellation beyond the entries' own rounding."""
    P = P.double()
    return P[..., 0, 0] * P[..., 1, 1] - P[..., 0, 1] * P[..., 1, 0]


def gaussian_nll_2d(r: torch.Tensor, P: torch.Tensor) -> torch.Tensor:
    """Per element 0.5 r^T P r - 0.5 log det P + log 2 pi (P1 Eq. 4), in float64.
    r (..., 2), P (..., 2, 2) with det P > 0 (callers mask first: log at det <= 0 would
    put NaN into the backward even for unselected elements)."""
    quad = torch.einsum("...i,...ij,...j->...", r.double(), P.double(), r.double())
    return 0.5 * quad - 0.5 * torch.log(det2(P)) + LOG_2PI


def precision_term(
    warp: torch.Tensor,
    conf: torch.Tensor,
    gt: torch.Tensor,
    prob: torch.Tensor,
    px_scale: torch.Tensor,
    max_px: float,
) -> tuple[torch.Tensor, int, int]:
    """Mean Gaussian NLL over GT prob 1 and |r| < max_px, r = detach(warp - gt) in pixels
    (px_scale = (W / 2, H / 2) of the training resolution), P from conf[..., 1:4].
    Pixels whose stored entries give det P <= 0 or a non-finite det (float32 rounding of
    a near-singular P inside RV2) are left out and counted. Returns (value, pixels used,
    pixels dropped)."""
    with torch.no_grad():
        r = (warp.float() - gt) * px_scale
        mask = (prob > PROB_VALID) & (r.norm(dim=-1) < max_px)
    if not bool(mask.any()):
        return conf.new_zeros((), dtype=torch.float32), 0, 0
    P = prec_mat_from_prec_params(conf[..., 1:4][mask])
    with torch.no_grad():
        det = det2(P)
        ok = torch.isfinite(det) & (det > 0)
    n_ok, n_bad = int(ok.sum()), int((~ok).sum())
    if n_ok == 0:
        return conf.new_zeros((), dtype=torch.float32), 0, n_bad
    return gaussian_nll_2d(r[mask][ok], P[ok]).mean().float(), n_ok, n_bad


# ---- the rebuilt objective ------------------------------------------------------
@dataclass(frozen=True)
class TermVariant:
    """Opt-in WRONG versions of the two terms only v2's objective has, for F2's negative
    controls (module docstring). The default instance is the objective itself, bit for
    bit. prec_unit multiplies the precision residual (the objective: 1, pixels of the
    training resolution); prec_per_grid divides it by the stride s (pixels of stride s's
    own grid; s = 1 unchanged). Both reach precision_term through its px_scale, so its 8
    px mask is read in the variant's unit. attn_target is attention_target's mode."""

    prec_unit: float = 1.0
    prec_per_grid: bool = False
    attn_target: str = "nearest"

    def __post_init__(self) -> None:
        if self.attn_target not in ATTN_TARGETS:
            raise ValueError(f"attn_target {self.attn_target!r} not in {ATTN_TARGETS}")
        if not (math.isfinite(self.prec_unit) and self.prec_unit > 0):
            raise ValueError(f"prec_unit must be finite and positive, got {self.prec_unit}")

    @property
    def is_default(self) -> bool:
        return self == TermVariant()

    def prec_px_scale(self, px_scale: torch.Tensor, stride: int) -> torch.Tensor:
        """precision_term's px_scale at `stride`: px_scale itself (the same tensor) when
        the factor is 1, so the default path is untouched."""
        factor = self.prec_unit / (stride if self.prec_per_grid else 1)
        return px_scale if factor == 1.0 else px_scale * factor


@dataclass
class Breakdown:
    """One evaluation: raw (unweighted) terms with their graphs, the weights, counts."""

    raw: dict[str, torch.Tensor]
    weights: dict[str, float]
    counts: dict[str, int]

    def family(self, name: str) -> torch.Tensor:
        """sum(weight * raw) over the family's terms (zero-weight terms skipped)."""
        parts = [self.weights[k] * self.raw[k] for k in FAMILIES[name] if self.weights[k] != 0]
        if not parts:
            return next(iter(self.raw.values())).new_zeros(())
        return torch.stack(parts).sum()

    def total(self) -> torch.Tensor:
        return torch.stack([self.family(f) for f in FAMILIES]).sum()


class V2Objective:
    """RoMa v2's objective rebuilt (module docstring). `gt_fn(batch, h, w)` defaults to
    gt_labels with cfg.loss_depth_read; tests inject a synthetic one. `variant` (default
    TermVariant(), the objective) is for F2's negative controls only."""

    def __init__(
        self, cfg: ObjectiveCfg, gt_fn: GtFn | None = None, variant: TermVariant | None = None
    ) -> None:
        self.cfg = cfg
        self.gt_fn = gt_fn or (lambda b, h, w: gt_labels(b, h, w, cfg.loss_depth_read))
        self.variant = TermVariant() if variant is None else variant

    def breakdown(self, preds: Mapping, batch: Mapping) -> Breakdown:
        cfg = self.cfg
        weights = cfg.weights()
        raw: dict[str, torch.Tensor] = {}
        counts: dict[str, int] = {}
        gts: dict[tuple[int, int], tuple[torch.Tensor, torch.Tensor]] = {}

        def gt(h: int, w: int):
            if (h, w) not in gts:  # one label build per grid (matcher and refiner_4 share)
                gts[(h, w)] = self.gt_fn(batch, h, w)
            return gts[(h, w)]

        H, W = preds["refiner_1_AB"]["warp"].shape[1:3]  # stride-1 grid = training res
        m = preds["matcher"]

        logits = m["attn_AB_logits"]
        _check_grid(logits, H, W, ATTN_STRIDE, "matcher attn_AB_logits")
        with torch.set_grad_enabled(torch.is_grad_enabled() and cfg.attn_weight != 0):
            raw["attn_nll"], counts["attn_valid"] = attention_nll(
                logits, *gt(logits.shape[1], logits.shape[2]), target=self.variant.attn_target
            )

        mw = m["warp_AB"]
        _check_grid(mw, H, W, MATCHER_STRIDE, "matcher warp_AB")
        g_m, p_m = gt(mw.shape[1], mw.shape[2])
        raw["matcher_warp"], counts["matcher_valid"] = warp_term(
            mw, g_m, p_m, cfg.c * MATCHER_STRIDE, cfg.alpha
        )
        raw["matcher_overlap"] = overlap_term(m["confidence_AB"][..., 0], p_m)

        px_scale = torch.tensor((W / 2, H / 2), device=mw.device, dtype=torch.float32)
        for s in REFINER_STRIDES:
            out = preds[f"refiner_{s}_AB"]
            w_s, c_s = out["warp"], out["confidence"]
            _check_grid(w_s, H, W, s, f"refiner_{s}_AB warp")
            if c_s.shape[-1] != 4:
                raise ValueError(f"refiner_{s}_AB confidence has {c_s.shape[-1]} channels, not 4")
            g_s, p_s = gt(w_s.shape[1], w_s.shape[2])
            raw[f"warp_{s}"], counts[f"valid_{s}"] = warp_term(w_s, g_s, p_s, cfg.c * s, cfg.alpha)
            raw[f"overlap_{s}"] = overlap_term(c_s[..., 0], p_s)
            prec_scale = self.variant.prec_px_scale(px_scale, s)
            raw[f"prec_{s}"], counts[f"prec_valid_{s}"], counts[f"prec_bad_det_{s}"] = (
                precision_term(w_s, c_s, g_s, p_s, prec_scale, cfg.prec_max_px)
            )
        return Breakdown(raw=raw, weights=weights, counts=counts)

    def __call__(self, preds: Mapping, batch: Mapping) -> tuple[torch.Tensor, dict[str, float]]:
        bd = self.breakdown(preds, batch)
        loss = bd.total()
        terms = {k: float(v.detach()) for k, v in bd.raw.items()}
        terms.update({k: float(v) for k, v in bd.counts.items()})
        terms["total"] = float(loss.detach())
        return loss, terms


def _check_grid(t: torch.Tensor, H: int, W: int, stride: int, name: str) -> None:
    if tuple(t.shape[1:3]) != (H // stride, W // stride):
        raise ValueError(f"{name} grid {tuple(t.shape[1:3])} != {(H // stride, W // stride)}")


def build_objective_v2(
    cfg: ObjectiveCfg, gt_fn: GtFn | None = None, variant: TermVariant | None = None
) -> V2Objective:
    return V2Objective(cfg, gt_fn, variant)


# ---- today's objective behind the same interface --------------------------------
class _WandbTap:
    """Stands in for robust_loss's module-level `wandb` during one call: records every
    logged value as a float, then forwards to the real object (a no-op under the
    trainer's wandb.init(mode="disabled"))."""

    def __init__(self, real, sink: dict) -> None:
        self._real, self._sink = real, sink

    def log(self, data, *a, **kw):
        self._sink.update({k: float(torch.as_tensor(v).detach()) for k, v in data.items()})
        return self._real.log(data, *a, **kw)

    def __getattr__(self, name):
        return getattr(self._real, name)


@contextmanager
def _tap_wandb(losses, sink: dict):
    g = type(losses).forward.__globals__  # robust_loss's module dict, however it was loaded
    real = g["wandb"]
    g["wandb"] = _WandbTap(real, sink)
    try:
        yield
    finally:
        g["wandb"] = real


class CurrentObjective:
    """Today's path: RobustLosses(v2_corresps(preds), batch). `losses` is the module the
    trainer builds; its value is not touched, the per-term values are read off its wandb
    logging."""

    def __init__(self, losses) -> None:
        self.losses = losses

    def __call__(self, preds: Mapping, batch: Mapping) -> tuple[torch.Tensor, dict[str, float]]:
        logged: dict[str, float] = {}
        with _tap_wandb(self.losses, logged):
            loss = self.losses(lib.v2_corresps(preds), batch)
        terms = dict(logged)
        terms["total"] = float(loss.detach())
        return loss, terms


def build_objective_current(cfg: ObjectiveCfg) -> CurrentObjective:
    """train_geowarp.build_objective itself (its romatch patch guard runs on import),
    fed the cfg's loss_depth_read: identical to what both trainers build today."""
    import train_geowarp as v1

    return CurrentObjective(
        v1.build_objective(SimpleNamespace(loss_depth_read=cfg.loss_depth_read))
    )
