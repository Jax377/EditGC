"""Fidelity tests for the reconstructed RoMa v2 objective on the original 2.0.1 weights.

The thresholds were fixed before testing.

  F1  PASS iff the median d2 = r^T P r lies in [0.69, 2.77] (a factor 2 around 2 ln 2).
  F2  PASS iff R_rebuilt <= 0.5 R_current for the matcher AND for refiners + VGG.

If either check fails, the script returns exit code 1.

F1, calibration (Windows romav2 venv, like scripts/geowarp_probe_v2.py). The HoliCity
warp ladder runs/holicity_warp/manifest.jsonl, pairs with flow_target > 0. Each pair
is rebuilt from its construction (src/gconbench/data/adapters/holicity_warp.py +
src/gconbench/data/renderers/gtwarp.py): the seed crop's planar-Z depth, K and Rt
(runs/holicity_test/inputs.jsonl), the synthetic dolly baseline 0.8 x median depth,
alpha re-solved with solve_alpha_for_flow (stride 4), then the z-buffered nearest
splat. The ground truth of A pixel p is the B pixel the splat wrote p's colour to,
rint(reproject(p)), valid only where B shows p (the last z-buffer winner, the same
numpy assignment as forward_warp). Every pair is checked before use: the re-rendered
image equals the stored PNG bit for bit, the re-solved alpha and the re-measured
median flow equal the manifest's strings; any mismatch aborts (--max-unverified 0).
The model runs RoMaV2.match at --res lr-only with geowarp_probe_v2.V2AsV1Matcher's
base setting (no hr, bidirectional, threshold None); warp_AB and precision_AB are
sampled bilinearly at the 512 A pixel centres, r = (warp - GT) in pixels of the
--res grid (P's unit: pixels of the stage input, see geowarp_v2_objective.py), and
d2 = r^T P r over GT-valid pixels with |r| < 8 px. Reported: median (gate, exact from
counters; median = the ceil(N/2)-th smallest d2), mean, P(d2 <= 2.30), P(d2 <= 5.99),
the reliability table (det(P)^(-1/4) binned against RMS |r| / sqrt 2), per flow
target, and for information the same against the continuous (unrounded) reprojection.
Also for information (not gated): the median d2 of the intermediate refiners 4 and 2,
their cumulative precision (confidence[..., 1:4] of refiner_{4,2}_AB, captured from the
forward match() runs) and warp sampled at the same A pixel centres, r in pixels of the
--res grid and the same 8 px mask, plus what that median would be if P were in pixels
of each stride's own grid instead (d2 / stride^2: r in stride-s grid pixels is r / s).
Per-pair records stream to f1_pairs.jsonl; a rerun skips pairs already there. The meta
file pins the setup (including device and local correlation kernel), so CPU and GPU
runs never pool in one output directory.

F2, closeness to a stationary point (WSL ~/roma_env, like the trainer). Untrained
2.0.1 at --res, frozen BatchNorm (train_geowarp.freeze_bn, the trainer's --freeze-bn),
the labels and data of configs/recipes/v2_round1_current.json (what round 1 trains on;
F2_RECIPE, read through train_geowarp_v2's own recipe CLI with overrides for the
resolution, the micro-batch and hypersim_tranches [1, 2], which F2's replay cells do not
read; f2_trainer_argv), 200 keyed micro-batches of 2: the first 100 of the
replay_megadepth and of the replay_bmvs index streams (train_geowarp.build_cells and
make_train_loader with --seed 0 and the recipe's item key; the B launcher's 30-scene
MegaDepth pool, which the recipe carries), interleaved MD, BMVS, MD, ... For each batch,
one forward (geowarp_v2_lib.forward_train) and the gradient over the trainable
parameters (geowarp_v2_lib.partition_params) of the current objective and of each term
family of the rebuilt one (the rebuilt total is their sum). Per group (matcher;
refiners + VGG features): R = |mean g| sqrt(N) / RMS_k |g_k - mean g|, streamed with
Welford's update (no gradient is stored). State is saved every --save-every batches;
--resume continues. The gate verdict is the one at 2 x --n-per-cell batches
(f2_summary_gate.json); --n-batches-max with --resume extends a finished F2 along the
same keyed schedule (e.g. 800 = 400 per replay cell), reported next to the gate.

F2 negative controls (f2 --controls; changelog 2026-10-17 17:45 (b), reading
pre-registered there): can F2's per-term R see a wrong reconstruction at all? Same
batches, model setup and schedule as F2, own output directory (default
<runs-root>/geowarp_v2/fidelity_f2_controls; the gated F2 files are only read, for
their per-term R). Per batch one forward, then one gradient per series, each its own R
per group (control_series_names): the precision NLL (refiners + VGG) correct, with the
residual x2 and x0.5 and in the per-grid unit r / s (strides 4 and 2), the 8 px mask
read in each variant's own unit; the attention NLL (matcher) correct, with the target
transposed (the token nearest (y, x)) and shifted one token in +x (clamped);
information only, the warp terms at c = 1e-3 and 1e-4 and the current objective per
RobustLosses term. Variants: geowarp_v2_objective.TermVariant. Reading, mechanical: a
term is discriminating iff every wrong variant has R >= 2 x the correct one's,
confirmed iff also the correct one is the smallest (controls_summary.{json,txt}; at
2 x --n-per-cell also controls_summary_gate.*). Exit 0 once written (no gate).

Use the RoMa v2 environment for f1 and the training environment for f2.
The f2 --controls option also evaluates negative controls.
CPU smoke (no GPU): add --cpu --res 320 --limit 2 (F2 and its controls: --res 160 --limit 2).
Extend a finished F2 to 800 batches: f2 --resume --n-batches-max 800.
"""

# ruff: noqa: N803, N806  (H, W, P, K: geometry names)
from __future__ import annotations

import os
import sys

if "--cpu" in sys.argv:  # hide the GPU BEFORE torch / romav2 pick a device
    # "-1", not "": on Windows an empty value deletes the variable and every GPU stays visible
    os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
os.environ.setdefault("TORCHDYNAMO_DISABLE", "1")

import argparse
import importlib.util
import json
import math
import random
import time
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F  # noqa: N812

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts" / "training"))

import geowarp_v2_lib as lib  # noqa: E402  (torch-only at import)

# ---- thresholds (changelog 2026-10-17 V3; do not change) -------------------------
F1_MEDIAN_RANGE = (0.69, 2.77)
F1_MAX_PX = 8.0
F2_RATIO_MAX = 0.5
CHI2_2_REPORT = (2.30, 5.99)  # chi^2_2 quantiles 0.683 and 0.95
CHI2_2_MEDIAN = 2 * math.log(2)

# ---- F1: HoliCity warp construction (holicity_warp.py, defaults it was built with) -
BASELINE_FRAC = 0.8
SOLVER_STRIDE = 4
SIGMA_EDGES = (0.0, 0.1, 0.2, 0.3, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 5.0, 8.0, math.inf)
LOG10_RANGE = (-8.0, 8.0)
BINS_PER_DECADE = 100
F1_INFO_STRIDES = (4, 2)  # intermediate refiners reported next to the gated stride 1
# what pins an F1 output directory: a rerun with another value refuses to pool
F1_META_KEYS = (
    "setting",
    "checkpoint",
    "checkpoint_weights_sha256",
    "max_px",
    "romav2",
    "device",
    "local_corr",
    "info_strides",
)

# ---- F2 ---------------------------------------------------------------------------
F2_CELLS = ("replay_megadepth", "replay_bmvs")
F2_GROUPS = ("matcher", "refiners_vgg")
LABEL_SETTINGS = ("depth_resize", "mask_resize", "epsilon_rescale", "loss_depth_read")
# the labels and data round 1 trains on, read through the trainer's recipe CLI
F2_RECIPE = REPO / "configs" / "recipes" / "v2_round1_current.json"
# the 30-scene MegaDepth pool in the training recipe (A1's: 28 train + 5006/5010 val)
B_MD_SCENES = (
    "0000,0012,0033,0037,0043,0044,0046,0050,0060,0071,0076,0102,0107,0117,0122,"
    "0130,0147,0176,0183,0237,0238,0243,0277,0312,0323,0389,0455,3346,5006,5010"
)

# ---- F2 negative controls (changelog 2026-10-17 17:45 (b); reading pre-registered) -
CONTROL_FACTOR = 2.0  # discriminating iff every wrong variant's R >= this x the correct R
# the group each novel term reaches: precision NLL refiners + VGG, attention NLL matcher
CONTROL_GROUP = {"attn_nll": "matcher", "refiner_prec": "refiners_vgg"}
# term -> {variant: geowarp_v2_objective.TermVariant kwargs}; "correct" = the objective
CONTROL_VARIANTS = {
    "refiner_prec": {
        "correct": {},
        "unit_x2": {"prec_unit": 2.0},
        "unit_x0.5": {"prec_unit": 0.5},
        "per_grid": {"prec_per_grid": True},
    },
    "attn_nll": {
        "correct": {},
        "transposed": {"attn_target": "transposed"},
        "shift_x": {"attn_target": "shift_x"},
    },
}
# information only: the warp terms at the rebuilt objective's c and at c = 1e-4
WARP_C = {"c=1e-3": 1e-3, "c=1e-4": 1e-4}
WARP_FAMILIES = {"matcher_warp": "matcher", "refiner_warp": "refiners_vgg"}
# information only: RobustLosses' per-scale terms (v2_corresps keys: 16 = matcher, 4, 2, 1)
CURRENT_TERMS = tuple(
    f"delta_{k}_loss_{s}" for s in (16, 4, 2, 1) for k in ("regression", "certainty")
)
CONTROLS_RULE = (
    "a term is discriminating iff every wrong variant has R >= 2 x the correct variant's "
    "R; confirmed iff discriminating and the correct variant has the smallest R"
)
# what makes the gated F2's per-term R comparable to the correct variants
F2_REFERENCE_KEYS = (
    "res",
    "seed",
    "batch_size",
    "n_per_cell",
    "md_scenes",
    "objective_cfg",
    "recipe_sha256",
    "item_key",
    "label_settings",
    "params",
)


# =====================================================================================
# F1 pure helpers
# =====================================================================================
def load_gtwarp():
    """src/gconbench/data/renderers/gtwarp.py by file path: pure numpy, so the romav2
    venv (no gconbench install) runs the exact construction code."""
    path = REPO / "src" / "gconbench" / "data" / "renderers" / "gtwarp.py"
    spec = importlib.util.spec_from_file_location("_gconbench_gtwarp", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def dolly_poses(depth_z: np.ndarray, K, Rt, baseline_frac: float = BASELINE_FRAC):
    """(k, rt_src, rt_dst) exactly as HoliCityWarpAdapter._crop_pairs builds them."""
    k = np.asarray(K, dtype=float)
    rt_src = np.asarray(Rt, dtype=float)
    r, t = rt_src[:, :3], rt_src[:, 3]
    center = -r.T @ t
    baseline = baseline_frac * float(np.nanmedian(depth_z))
    c_dst = center + baseline * r[0]
    rt_dst = np.concatenate([r, (-r @ c_dst)[:, None]], axis=1)
    return k, rt_src, rt_dst


def rendered_correspondence(gtwarp, depth_z, k, rt_src, rt_a) -> dict:
    """Per A pixel, the B pixel gtwarp.forward_warp wrote its colour to and whether B
    shows it there. Same reprojection, rounding, in-frame test, z-buffer and winner
    rule as forward_warp; `writer[q]` is the source index whose colour B shows at q,
    from the same numpy assignment forward_warp uses for the colours."""
    h, w = depth_z.shape
    u, v, zd = gtwarp.reproject(depth_z, k, rt_src, rt_a)
    ui, vi, zf = np.rint(u).reshape(-1), np.rint(v).reshape(-1), zd.reshape(-1)
    ok = np.isfinite(ui) & np.isfinite(vi) & (ui >= 0) & (ui < w) & (vi >= 0) & (vi < h)
    tgt = vi[ok].astype(np.int64) * w + ui[ok].astype(np.int64)
    zok = zf[ok]
    zbuf = np.full(h * w, np.inf)
    np.minimum.at(zbuf, tgt, zok)
    winner = zok <= zbuf[tgt] + 1e-6
    src = np.flatnonzero(ok)
    writer = np.full(h * w, -1, dtype=np.int64)
    writer[tgt[winner]] = src[winner]
    valid = np.zeros(h * w, dtype=bool)
    valid[src] = writer[tgt] == src
    return {
        "ui": ui.reshape(h, w),
        "vi": vi.reshape(h, w),
        "u": u,
        "v": v,
        "valid": valid.reshape(h, w),
        "writer": writer,
    }


def render_from_writer(rgb: np.ndarray, writer: np.ndarray) -> np.ndarray:
    """B rebuilt from the writer map (fill 0), for the consistency check against
    forward_warp's own image."""
    h, w = rgb.shape[:2]
    out = np.zeros((h * w, 3), dtype=np.uint8)
    m = writer >= 0
    out[m] = rgb.reshape(-1, 3)[writer[m]]
    return out.reshape(h, w, 3)


def index_to_norm(i, n: int):
    """Pixel index (integer-centred, gtwarp's convention) -> normalised [-1, 1] with
    pixel centres at -1 + (2 i + 1) / n (RV2 / V1 convention)."""
    return (2.0 * i + 1.0) / n - 1.0


def sample_at_centres(field: torch.Tensor, H: int, W: int) -> np.ndarray:
    """(1, R, R', C) channels-last field sampled bilinearly at the (H, W) pixel centres
    (normalised coordinates, align_corners False) -> (H, W, C) float64."""
    grid = lib.normalized_grid(H, W, device=field.device)
    out = F.grid_sample(
        field.permute(0, 3, 1, 2).float(), grid, mode="bilinear", align_corners=False
    )
    return out[0].permute(1, 2, 0).double().cpu().numpy()


def pair_d2(
    pred_warp: np.ndarray,
    pred_prec: np.ndarray,
    gt_norm: np.ndarray,
    valid: np.ndarray,
    px_scale: tuple[float, float],
    max_px: float = F1_MAX_PX,
) -> dict:
    """d2 = r^T P r, the predicted std det(P)^(-1/4) and |r|^2 over GT-valid pixels with
    |r| < max_px; r = (pred - gt) * px_scale in pixels of the model's grid. pred_prec
    (..., 3) = (p00, p10, p11). Pixels with det P <= 0 or non-finite values are counted
    and left out."""
    r = (pred_warp - gt_norm) * np.asarray(px_scale, dtype=np.float64)
    r2 = (r * r).sum(-1)
    finite = np.isfinite(r2) & np.isfinite(pred_prec).all(-1)
    m = valid & finite & (np.sqrt(np.where(finite, r2, np.inf)) < max_px)
    p00, p10, p11 = (pred_prec[..., i][m] for i in range(3))
    rx, ry = r[..., 0][m], r[..., 1][m]
    det = p00 * p11 - p10 * p10
    ok = det > 0
    d2 = (p00 * rx * rx + 2 * p10 * rx * ry + p11 * ry * ry)[ok]
    return {
        "d2": d2,
        "sigma": det[ok] ** -0.25,
        "r2": (rx * rx + ry * ry)[ok],
        "n_valid": int(valid.sum()),
        "n_gate": int(m.sum()),
        "n_bad_det": int((~ok).sum()),
    }


class D2Stats:
    """Streaming d2 statistics: log histogram (median estimate), exact counters at the
    gate bounds and the report thresholds, sums, and the reliability bins. Mergeable
    and serialisable per pair (sparse histogram)."""

    THRESH_LT = (F1_MEDIAN_RANGE[0],)
    THRESH_LE = (CHI2_2_MEDIAN, CHI2_2_REPORT[0], F1_MEDIAN_RANGE[1], CHI2_2_REPORT[1])

    def __init__(self) -> None:
        self.nbins = int((LOG10_RANGE[1] - LOG10_RANGE[0]) * BINS_PER_DECADE)
        self.hist = np.zeros(self.nbins + 2, dtype=np.int64)  # [under, bins..., over]
        self.n = 0
        self.sum_d2 = 0.0
        self.lt = np.zeros(len(self.THRESH_LT), dtype=np.int64)
        self.le = np.zeros(len(self.THRESH_LE), dtype=np.int64)
        nb = len(SIGMA_EDGES) - 1
        self.rel_n = np.zeros(nb, dtype=np.int64)
        self.rel_sigma = np.zeros(nb)
        self.rel_r2 = np.zeros(nb)

    def _bin(self, d2: np.ndarray) -> np.ndarray:
        """0 = below 10^-8 (d2 = 0 included), nbins + 1 = above 10^8."""
        lg = np.log10(np.maximum(d2, 10 ** (LOG10_RANGE[0] - 1)))
        lg = np.clip(lg, LOG10_RANGE[0] - 1, LOG10_RANGE[1] + 1)
        b = np.floor((lg - LOG10_RANGE[0]) * BINS_PER_DECADE).astype(np.int64) + 1
        return np.clip(b, 0, self.nbins + 1)

    def add(self, d2: np.ndarray, sigma: np.ndarray, r2: np.ndarray) -> None:
        d2 = np.asarray(d2, dtype=np.float64)
        self.n += d2.size
        self.sum_d2 += float(d2.sum())
        self.hist += np.bincount(self._bin(d2), minlength=self.nbins + 2)
        self.lt += np.array([(d2 < t).sum() for t in self.THRESH_LT], dtype=np.int64)
        self.le += np.array([(d2 <= t).sum() for t in self.THRESH_LE], dtype=np.int64)
        k = np.clip(np.searchsorted(SIGMA_EDGES, sigma, side="right") - 1, 0, len(self.rel_n) - 1)
        self.rel_n += np.bincount(k, minlength=len(self.rel_n))
        self.rel_sigma += np.bincount(k, weights=sigma, minlength=len(self.rel_n))
        self.rel_r2 += np.bincount(k, weights=r2, minlength=len(self.rel_n))

    def merge(self, other: D2Stats) -> None:
        for name in ("hist", "lt", "le", "rel_n", "rel_sigma", "rel_r2"):
            setattr(self, name, getattr(self, name) + getattr(other, name))
        self.n += other.n
        self.sum_d2 += other.sum_d2

    def to_record(self) -> dict:
        nz = np.flatnonzero(self.hist)
        return {
            "n": self.n,
            "sum_d2": self.sum_d2,
            "hist": [[int(i), int(self.hist[i])] for i in nz],
            "lt": self.lt.tolist(),
            "le": self.le.tolist(),
            "rel_n": self.rel_n.tolist(),
            "rel_sigma": self.rel_sigma.tolist(),
            "rel_r2": self.rel_r2.tolist(),
        }

    @classmethod
    def from_record(cls, rec: dict) -> D2Stats:
        s = cls()
        s.n, s.sum_d2 = int(rec["n"]), float(rec["sum_d2"])
        for i, c in rec["hist"]:
            s.hist[i] = c
        s.lt = np.asarray(rec["lt"], dtype=np.int64)
        s.le = np.asarray(rec["le"], dtype=np.int64)
        s.rel_n = np.asarray(rec["rel_n"], dtype=np.int64)
        s.rel_sigma = np.asarray(rec["rel_sigma"], dtype=np.float64)
        s.rel_r2 = np.asarray(rec["rel_r2"], dtype=np.float64)
        return s

    def quantile_estimate(self, rank: int) -> float:
        """The rank-th smallest d2 (1-based) from the histogram, log-linear inside its
        bin (resolution 10^(1/BINS_PER_DECADE))."""
        if self.n == 0:
            return float("nan")
        cum = np.cumsum(self.hist)
        b = int(np.searchsorted(cum, rank))
        if b == 0:
            return 10 ** LOG10_RANGE[0]
        if b == self.nbins + 1:
            return 10 ** LOG10_RANGE[1]
        before = cum[b - 1]
        frac = (rank - before - 0.5) / self.hist[b]
        lg = LOG10_RANGE[0] + (b - 1 + frac) / BINS_PER_DECADE
        return float(10**lg)

    def summary(self) -> dict:
        n = self.n
        rank = (n + 1) // 2  # ceil(N / 2)
        lt = dict(zip(self.THRESH_LT, self.lt.tolist(), strict=True))
        le = dict(zip(self.THRESH_LE, self.le.tolist(), strict=True))
        lo, hi = F1_MEDIAN_RANGE
        # exact: the rank-th smallest d2 is >= lo iff fewer than `rank` values are < lo,
        # and <= hi iff at least `rank` values are <= hi
        passed = n > 0 and lt[lo] < rank and le[hi] >= rank
        rel = []
        for i in range(len(self.rel_n)):
            c = int(self.rel_n[i])
            rel.append(
                {
                    "sigma_bin": [SIGMA_EDGES[i], SIGMA_EDGES[i + 1]],
                    "n": c,
                    "mean_pred_sigma_px": float(self.rel_sigma[i] / c) if c else None,
                    "rms_r_over_sqrt2_px": float(math.sqrt(self.rel_r2[i] / c / 2)) if c else None,
                }
            )
        return {
            "n": n,
            "median_d2_estimate": self.quantile_estimate(rank),
            "mean_d2": self.sum_d2 / n if n else float("nan"),
            "frac_d2_lt_0.69": lt[lo] / n if n else float("nan"),
            "frac_d2_le_1.386": le[CHI2_2_MEDIAN] / n if n else float("nan"),
            "frac_d2_le_2.30": le[CHI2_2_REPORT[0]] / n if n else float("nan"),
            "frac_d2_le_2.77": le[hi] / n if n else float("nan"),
            "frac_d2_le_5.99": le[CHI2_2_REPORT[1]] / n if n else float("nan"),
            "gate_median_range": list(F1_MEDIAN_RANGE),
            "gate_pass": bool(passed),
            "reliability": rel,
        }


@contextmanager
def capture_forward(model):
    """with capture_forward(model) as out: model.match(...) -> out holds the dict the
    model's forward() returned during match() (RoMaV2.forward: matcher and refiner_{s}_AB
    outputs, which match() itself drops). A forward hook, removed on exit."""
    out: dict = {}

    def hook(_module, _inputs, output):
        out.clear()
        out.update(output)

    handle = model.register_forward_hook(hook)
    try:
        yield out
    finally:
        handle.remove()


def stride_d2_records(
    fwd: dict, gt_norm: np.ndarray, valid: np.ndarray, px_scale, strides=F1_INFO_STRIDES
) -> dict:
    """{f"rendered_s{s}": D2Stats record} for the intermediate refiners: refiner_{s}_AB's
    warp and cumulative precision parameters confidence[..., 1:4] = (p00, p10, p11),
    sampled bilinearly at the (H, W) A pixel centres of gt_norm, d2 by pair_d2 with r in
    pixels of the model grid (px_scale, as the gated stride 1) and the same 8 px mask.
    Plus f"rendered_s{s}_counts"."""
    H, W = valid.shape
    out = {}
    for s in strides:
        r = fwd[f"refiner_{s}_AB"]
        warp = sample_at_centres(r["warp"][:1], H, W)
        prec = sample_at_centres(r["confidence"][:1, ..., 1:4], H, W)
        d = pair_d2(warp, prec, gt_norm, valid, px_scale)
        st = D2Stats()
        st.add(d["d2"], d["sigma"], d["r2"])
        out[f"rendered_s{s}"] = st.to_record()
        out[f"rendered_s{s}_counts"] = {k: d[k] for k in ("n_valid", "n_gate", "n_bad_det")}
    return out


def stride_summary(stats: D2Stats, stride: int, pairs: int) -> dict:
    """Median and mean d2 of one stride with r in pixels of the model grid, and the
    same if P were in pixels of the stride's own grid: r there is r / stride, so d2 /
    stride^2 (the order statistic scales with it)."""
    n = stats.n
    med = stats.quantile_estimate((n + 1) // 2)
    mean = stats.sum_d2 / n if n else float("nan")
    le = dict(zip(stats.THRESH_LE, stats.le.tolist(), strict=True))
    return {
        "stride": stride,
        "pairs": pairs,
        "n": n,
        "median_d2_model_grid_px": med,
        "mean_d2_model_grid_px": mean,
        "frac_d2_le_1.386": le[CHI2_2_MEDIAN] / n if n else float("nan"),
        "median_d2_if_own_grid_unit": med / stride**2,
        "mean_d2_if_own_grid_unit": mean / stride**2,
    }


# =====================================================================================
# F2 pure helpers
# =====================================================================================
class GradWelford:
    """Streaming R = |mean g| sqrt(N) / RMS_k |g_k - mean g| over N gradient vectors
    given as lists of tensors (None = zero), Welford's update: mean (float32 tensors on
    `device`) and M2 = sum_k |g_k - mean|^2 (float64). Nothing per k is stored. The mean
    is allocated at the first non-None gradient (before it every g_k was 0, so mean 0
    and M2 0 are exact)."""

    def __init__(self, shapes, device) -> None:
        self.shapes = [tuple(s) for s in shapes]
        self.device = torch.device(device)
        self.n = 0
        self.m2 = 0.0
        self.mean: list[torch.Tensor] | None = None

    def update(self, grads) -> None:
        if len(grads) != len(self.shapes):
            raise ValueError(f"{len(grads)} gradients for {len(self.shapes)} parameters")
        self.n += 1
        if self.mean is None:
            if all(g is None for g in grads):
                return
            self.mean = [torch.zeros(s, device=self.device) for s in self.shapes]
        m2 = 0.0
        for i, g in enumerate(grads):
            mu = self.mean[i]
            gi = torch.zeros_like(mu) if g is None else g.detach().to(self.device, torch.float32)
            delta = gi - mu
            mu += delta / self.n
            m2 += float((delta.double() * (gi - mu).double()).sum())
        self.m2 += m2

    def mean_norm(self) -> float:
        if self.mean is None:
            return 0.0
        return math.sqrt(sum(float(m.double().pow(2).sum()) for m in self.mean))

    def rms_dev(self) -> float:
        return math.sqrt(self.m2 / self.n) if self.n else float("nan")

    def r(self) -> float:
        mn, rms = self.mean_norm(), self.rms_dev()
        if self.n == 0 or (mn == 0 and rms == 0):
            return float("nan")
        return mn * math.sqrt(self.n) / rms if rms > 0 else math.inf

    def state_dict(self) -> dict:
        mean = None if self.mean is None else [m.cpu() for m in self.mean]
        return {"n": self.n, "m2": self.m2, "mean": mean, "shapes": self.shapes}

    def load_state_dict(self, st: dict) -> None:
        if [tuple(s) for s in st["shapes"]] != self.shapes:
            raise RuntimeError("saved accumulator has other parameter shapes")
        self.n, self.m2 = int(st["n"]), float(st["m2"])
        self.mean = None if st["mean"] is None else [m.to(self.device) for m in st["mean"]]


def r_statistic_direct(G: torch.Tensor) -> float:
    """Two-pass reference of GradWelford.r for G (N, D)."""
    G = G.double()
    mu = G.mean(0)
    rms = float(((G - mu) ** 2).sum(1).mean().sqrt())
    return float(mu.norm()) * math.sqrt(G.shape[0]) / rms


def f2_schedule(n_per_cell: int, limit: int | None = None) -> list[tuple[int, str, int]]:
    """[(k, cell, j)]: batch k is the j-th batch of `cell`'s keyed stream; the cells
    alternate (MD, BMVS, MD, ...) so a --limit covers both."""
    out = [(k, F2_CELLS[k % 2], k // 2) for k in range(2 * n_per_cell)]
    return out[:limit] if limit else out


def f2_plan(n_per_cell: int, n_batches_max: int | None, limit: int | None):
    """(schedule, n_gate). n_gate = 2 x n_per_cell, where the pre-registered verdict is
    read. The schedule is n_batches_max long (default n_gate); a longer one continues the
    same interleaved keyed streams (f2_schedule is prefix-stable), so a finished F2
    extends with --resume. --limit cuts it (smoke)."""
    n_gate = 2 * n_per_cell
    total = n_gate if n_batches_max is None else n_batches_max
    if total < n_gate:
        raise SystemExit(
            f"--n-batches-max {total} is below the gate's 2 x --n-per-cell = {n_gate}; "
            "use --limit for a shorter smoke"
        )
    sched = f2_schedule((total + 1) // 2)[:total]
    return (sched[:limit] if limit else sched), n_gate


def cell_batches_done(n_done: int) -> dict[str, int]:
    """Batches each cell's stream served in the first n_done scheduled batches."""
    return {c: (n_done - i + 1) // 2 for i, c in enumerate(F2_CELLS)}


def r_ratio_verdict(r_current: float, r_rebuilt: float) -> bool:
    return bool(math.isfinite(r_rebuilt) and r_rebuilt <= F2_RATIO_MAX * r_current)


# =====================================================================================
# F2 negative controls pure helpers (changelog 2026-10-17 17:45 (b))
# =====================================================================================
def control_series_names() -> list[str]:
    """Every series the controls accumulate, in processing order: the two novel terms'
    correct and wrong variants, the warp terms at both knee constants, and the current
    objective's per-scale terms."""
    names = [f"{t}|{v}" for t, vs in CONTROL_VARIANTS.items() for v in vs]
    names += [f"{f}|{c}" for f in WARP_FAMILIES for c in WARP_C]
    return names + [f"current|{n}" for n in CURRENT_TERMS]


class BatchLabelCache:
    """gt_fn shared by several objectives on one batch: each (h, w) label set is built
    once per batch. The batch it was built for is held, so a new batch rebuilds."""

    def __init__(self, fn) -> None:
        self.fn = fn
        self._batch = None
        self._cache: dict = {}

    def __call__(self, batch, h: int, w: int):
        if batch is not self._batch:
            self._batch, self._cache = batch, {}
        if (h, w) not in self._cache:
            self._cache[(h, w)] = self.fn(batch, h, w)
        return self._cache[(h, w)]


def control_evaluations(cfg, gt_fn=None) -> list[tuple[str, object, dict[str, str]]]:
    """[(name, objective, {series: family})]: the rebuilt objective itself (the correct
    variants of both novel terms and the warp terms at its c = 1e-3), one TermVariant
    objective per wrong variant, and the rebuilt objective at c = 1e-4. All share one
    BatchLabelCache around gt_fn (default: gt_labels with cfg.loss_depth_read, the
    rebuilt objective's own)."""
    from dataclasses import replace

    import geowarp_v2_objective as gobj

    if cfg.c != WARP_C["c=1e-3"]:
        raise ValueError(f"the controls read the rebuilt objective at c = 1e-3, cfg has {cfg.c}")
    labels = BatchLabelCache(
        gt_fn or (lambda b, h, w: gobj.gt_labels(b, h, w, cfg.loss_depth_read))
    )
    picks = {f"{t}|correct": t for t in CONTROL_VARIANTS}
    picks |= {f"{f}|c=1e-3": f for f in WARP_FAMILIES}
    evals = [("correct", gobj.build_objective_v2(cfg, labels), picks)]
    for t, variants in CONTROL_VARIANTS.items():
        for name, kw in variants.items():
            if name != "correct":
                o = gobj.build_objective_v2(cfg, labels, gobj.TermVariant(**kw))
                evals.append((f"{t}|{name}", o, {f"{t}|{name}": t}))
    c4 = replace(cfg, c=WARP_C["c=1e-4"])
    evals.append(
        ("c=1e-4", gobj.build_objective_v2(c4, labels), {f"{f}|c=1e-4": f for f in WARP_FAMILIES})
    )
    return evals


def control_terms(evals, preds, batch) -> tuple[dict, dict]:
    """({series: term tensor with its graph}, {evaluation: counts}) on one forward."""
    vals, counts = {}, {}
    for name, o, picks in evals:
        bd = o.breakdown(preds, batch)
        for series, fam in picks.items():
            vals[series] = bd.family(fam)
        counts[name] = dict(bd.counts)
    return vals, counts


class _TermTap:
    """Stands in for robust_loss's module-level `wandb` during one call and keeps every
    logged value as given, tensors with their graphs (geowarp_v2_objective._WandbTap
    keeps floats); forwards to the real object."""

    def __init__(self, real, sink: dict) -> None:
        self._real, self._sink = real, sink

    def log(self, data, *a, **kw):
        self._sink.update(data)
        return self._real.log(data, *a, **kw)

    def __getattr__(self, name):
        return getattr(self._real, name)


def current_term_tensors(current, preds, batch) -> tuple[torch.Tensor, dict]:
    """(total, {name: tensor}) of the current objective (geowarp_v2_objective's
    CurrentObjective: RobustLosses on v2_corresps): its per-scale CURRENT_TERMS, read off
    its wandb logging WITH their graphs. The total is ce_weight x certainty + regression
    summed over scales, as RobustLosses.forward adds them."""
    g = type(current.losses).forward.__globals__  # robust_loss's module dict
    real = g["wandb"]
    logged: dict = {}
    g["wandb"] = _TermTap(real, logged)
    try:
        loss = current.losses(lib.v2_corresps(preds), batch)
    finally:
        g["wandb"] = real
    missing = [n for n in CURRENT_TERMS if n not in logged]
    if missing:
        raise RuntimeError(f"the current objective did not log {missing}")
    return loss, {n: logged[n] for n in CURRENT_TERMS}


def controls_reading(r: dict[str, float], factor: float = CONTROL_FACTOR) -> dict:
    """The pre-registered reading for one term, mechanically: r = {"correct": R, wrong
    variant: R, ...}. Discriminating iff every wrong variant has R >= factor x the
    correct R (NaN never qualifies); confirmed iff discriminating and the correct R is
    strictly the smallest."""
    rc = r.get("correct", float("nan"))
    wrong = {k: v for k, v in r.items() if k != "correct"}
    usable = math.isfinite(rc) and rc != 0
    disc = bool(wrong) and all(v >= factor * rc for v in wrong.values())
    smallest = bool(wrong) and all(rc < v for v in wrong.values())
    return {
        "R": dict(r),
        "ratio_wrong_over_correct": {
            k: (v / rc if usable else float("nan")) for k, v in wrong.items()
        },
        "factor": factor,
        "discriminating": bool(disc),
        "correct_smallest": bool(smallest),
        "confirmed": bool(disc and smallest),
    }


def controls_summary(r_table: dict, n: int, skipped: int, meta: dict, f2_reference=None) -> dict:
    """r_table {series: {group: R}} (groups the series reached) -> the reading of both
    novel terms, each in the group it reaches (CONTROL_GROUP), plus the information
    series."""
    nan = float("nan")
    reading = {}
    for term, group in CONTROL_GROUP.items():
        r = {v: r_table.get(f"{term}|{v}", {}).get(group, nan) for v in CONTROL_VARIANTS[term]}
        reading[term] = {"group": group, **controls_reading(r)}
    warp = {}
    for fam, group in WARP_FAMILIES.items():
        r = {c: r_table.get(f"{fam}|{c}", {}).get(group, nan) for c in WARP_C}
        ref = r["c=1e-3"]
        warp[fam] = {
            "group": group,
            "R": r,
            "ratio_c=1e-4_over_c=1e-3": r["c=1e-4"] / ref if ref and math.isfinite(ref) else nan,
        }
    return {
        "gate": "F2-controls",
        "N": n,
        "skipped_nonfinite_term": skipped,
        "factor": CONTROL_FACTOR,
        "rule": CONTROLS_RULE,
        "reading": reading,
        "all_confirmed": all(d["confirmed"] for d in reading.values()),
        "information": {
            "warp": warp,
            "current_per_term": {
                n_: dict(r_table.get(f"current|{n_}", {})) for n_ in CURRENT_TERMS
            },
        },
        "R": r_table,
        "f2_gate_reference": f2_reference,
        "meta": meta,
    }


def _verdict(d: dict) -> str:
    return ("discriminating" if d["discriminating"] else "NOT discriminating") + (
        ", confirmed" if d["confirmed"] else ", NOT confirmed"
    )


def controls_text(s: dict) -> str:
    lines = [
        "F2 negative controls, untrained romav2 2.0.1 (changelog 2026-10-17 17:45 (b); "
        "reading pre-registered there)",
        f"N = {s['N']} micro-batches of the F2 schedule (skipped, non-finite term: "
        f"{s['skipped_nonfinite_term']}); one forward per batch, one gradient per term variant",
        "per-term R = |mean g| sqrt(N) / RMS |g_k - mean g| over the group the term reaches",
        f"rule: {s['rule']}",
        "",
    ]
    for term, d in s["reading"].items():
        lines.append(f"{term} ({d['group']}): {_verdict(d)}")
        for v, r in d["R"].items():
            ratio = d["ratio_wrong_over_correct"].get(v)
            extra = "" if ratio is None else f"   wrong / correct {ratio:.4g}"
            lines.append(f"  {v:>11}  R {r:.4g}{extra}")
    lines += [
        "both novel terms confirmed: " + ("yes" if s["all_confirmed"] else "no"),
        "",
        "information only, no reading:",
        "  warp term R at c=1e-3 / c=1e-4 (ratio c=1e-4 / c=1e-3)",
    ]
    for fam, d in s["information"]["warp"].items():
        r = d["R"]
        lines.append(
            f"    {fam} ({d['group']}): {r['c=1e-3']:.4g} / {r['c=1e-4']:.4g} "
            f"({d['ratio_c=1e-4_over_c=1e-3']:.4g})"
        )
    lines.append("  current objective (RobustLosses), R per term in the group it reaches")
    for name, groups in s["information"]["current_per_term"].items():
        lines.append(f"    {name:>26}: " + "  ".join(f"{g} {v:.4g}" for g, v in groups.items()))
    ref = s.get("f2_gate_reference")
    if ref:
        lines.append(
            f"  gated F2 per-term R at N = {ref['N']} (same setup: "
            f"{'yes' if ref['same_setup'] else 'NO ' + str(ref['differs_in'])}; the correct "
            "variants reproduce these up to GPU nondeterminism): "
            + "  ".join(f"{k} {v:.4g}" for k, v in ref["R_per_term"].items())
        )
    return "\n".join(lines) + "\n"


def controls_r_table(acc: dict) -> tuple[dict, dict]:
    """({series: {group: R}}, {series: {group: {mean_norm, rms_dev}}}) over the groups
    each series reached (an accumulator whose mean was never allocated is left out)."""
    table: dict = {}
    stats: dict = {}
    for (s, g), w in acc.items():
        if w.mean is None:
            continue
        table.setdefault(s, {})[g] = w.r()
        stats.setdefault(s, {})[g] = {"mean_norm": w.mean_norm(), "rms_dev": w.rms_dev()}
    return table, stats


def f2_gate_reference(path: Path, meta: dict) -> dict | None:
    """The gated F2's per-term R (read only), with whether it ran on the same batches,
    labels and model setup as this run; None when the file is absent."""
    if not path.is_file():
        return None
    gate = json.loads(path.read_text(encoding="utf-8"))
    gm, mine = gate.get("meta", {}), json.loads(json.dumps(meta))
    diff = [k for k in F2_REFERENCE_KEYS if gm.get(k) != mine.get(k)]
    return {
        "path": str(path),
        "N": gate.get("N"),
        "same_setup": not diff,
        "differs_in": diff,
        "code_same": gm.get("code") == mine.get("code"),
        "R_per_term": {f: v for d in gate["groups"].values() for f, v in d["R_per_term"].items()},
    }


# =====================================================================================
# shared
# =====================================================================================
def jsonl_records(path: Path) -> list[dict]:
    if not path.is_file():
        return []
    out = []
    with path.open(encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                out.append(json.loads(line))
    return out


def check_or_write_meta(path: Path, meta: dict, keys) -> None:
    """Refuse to continue an output dir that was produced with another setup."""
    if path.is_file():
        old = json.loads(path.read_text(encoding="utf-8"))
        diff = {k: (old.get(k), meta.get(k)) for k in keys if old.get(k) != meta.get(k)}
        if diff:
            raise SystemExit(f"{path.parent} was produced with another setup {diff}; use --out")
    else:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(meta, indent=2, sort_keys=True), encoding="utf-8")


def default_runs_root() -> Path:
    return Path(os.environ.get("GCONBENCH_RUNS_ROOT") or REPO / "runs")


def default_data_root() -> Path:
    return Path(os.environ.get("GCONBENCH_DATA_ROOT") or REPO / "data")


def build_v2_model(*, cpu: bool, checkpoint: str | None):
    """Hash check, native local correlation, numerics flags, one model (the probe's
    and the trainer's setup), optionally a GeoWarp v2 checkpoint on top."""
    weights = lib.verify_base_weights()
    corr = lib.set_local_corr("native")
    flags = lib.pin_torch_flags(cudnn_tf32=True)
    from romav2.device import device

    if device.type != "cuda" and not cpu:
        raise SystemExit(f"romav2 picked device {device}; pass --cpu for a CPU run")
    model = lib.build_romav2(setting="base", compile=False)
    ck_sha = None
    if checkpoint:
        ck = torch.load(checkpoint, map_location=device, weights_only=True)
        lib.load_v2_weights(model, ck)
        ck_sha = lib.state_dict_sha256(ck["model"])
    env = {
        "weights": str(weights),
        "local_corr": corr,
        "torch_flags": flags,
        "checkpoint": checkpoint,
        "checkpoint_weights_sha256": ck_sha,
    }
    return model, device, env


# =====================================================================================
# F1
# =====================================================================================
def f1_tasks(manifest: Path, limit: int | None) -> list[dict]:
    rows = [r for r in jsonl_records(manifest) if float(r["provenance"]["flow_target"]) > 0]
    return rows[:limit] if limit else rows


def apply_probe_setting(model, res: int) -> dict:
    """geowarp_probe_v2.V2AsV1Matcher(res=res, precise=False)'s operating point."""
    model.apply_setting("base")
    model.H_lr = model.W_lr = res
    model.H_hr = model.W_hr = None
    model.bidirectional = True
    model.threshold = None
    keys = ("H_lr", "W_lr", "H_hr", "W_hr", "bidirectional", "threshold")
    return {k: getattr(model, k) for k in keys}


def f1_pair(model, gtwarp, row: dict, seed: dict, data_root: Path, cache: dict) -> dict:
    """One pair: verify the reconstruction, run match(), return its record."""
    from PIL import Image

    prov = row["provenance"]
    crop = prov["crop_id"]
    if cache.get("crop") != crop:
        depth = np.load(data_root / seed["geometry"]["depth_gt"]["path"])
        cam = seed["geometry"]["camera"]
        k, rt_src, rt_dst = dolly_poses(depth, cam["K"], cam["Rt"])
        rgb = np.asarray(Image.open(data_root / seed["input"]["path"]).convert("RGB"))
        cache.clear()
        cache.update(crop=crop, depth=depth, k=k, rt_src=rt_src, rt_dst=rt_dst, rgb=rgb)
    depth, k, rt_src, rt_dst, rgb = (cache[x] for x in ("depth", "k", "rt_src", "rt_dst", "rgb"))
    if row["input"]["path"] != seed["input"]["path"]:
        raise ValueError(f"{row['pair_id']}: input {row['input']['path']} is not the seed crop")
    target = float(prov["flow_target"])
    alpha = gtwarp.solve_alpha_for_flow(depth, k, rt_src, rt_dst, target, stride=SOLVER_STRIDE)
    if alpha is None:
        raise ValueError(f"{row['pair_id']}: target {target} unreachable on re-solve")
    rt_a = gtwarp.interpolate_pose(rt_src, rt_dst, alpha)
    warped, stats = gtwarp.warp_severity(rgb, depth, k, rt_src, rt_a)
    corr = rendered_correspondence(gtwarp, depth, k, rt_src, rt_a)
    stored = np.asarray(Image.open(data_root / row["output"]["path"]).convert("RGB"))
    checks = {
        "image_equal": bool(np.array_equal(warped, stored)),
        "writer_render_equal": bool(
            np.array_equal(render_from_writer(rgb, corr["writer"]), warped)
        ),
        "alpha_equal": f"{alpha:.4f}" == prov["alpha"],
        "severity_equal": f"{stats['median_flow_px']:.4f}" == prov["severity"],
    }
    rec = {
        "pair_id": row["pair_id"],
        "crop_id": crop,
        "flow_target": target,
        "alpha": alpha,
        "checks": checks,
        "verified": all(checks.values()),
    }
    if not rec["verified"]:
        return rec

    h, w = depth.shape
    with torch.no_grad(), capture_forward(model) as fwd:
        p = model.match(
            str(data_root / row["input"]["path"]), str(data_root / row["output"]["path"])
        )
    R_h, R_w = p["warp_AB"].shape[1:3]
    P = p["precision_AB"]
    prec = torch.stack((P[..., 0, 0], P[..., 1, 0], P[..., 1, 1]), dim=-1)
    pred_warp = sample_at_centres(p["warp_AB"], h, w)
    pred_prec = sample_at_centres(prec, h, w)
    scale = (R_w / 2, R_h / 2)  # normalised -> pixels of the match() grid
    gt_r = np.stack((index_to_norm(corr["ui"], w), index_to_norm(corr["vi"], h)), axis=-1)
    gt_c = np.stack((index_to_norm(corr["u"], w), index_to_norm(corr["v"], h)), axis=-1)
    for name, gt in (("rendered", gt_r), ("continuous", gt_c)):
        out = pair_d2(pred_warp, pred_prec, gt, corr["valid"], scale)
        s = D2Stats()
        s.add(out["d2"], out["sigma"], out["r2"])
        rec[name] = s.to_record()
        rec[f"{name}_counts"] = {k2: out[k2] for k2 in ("n_valid", "n_gate", "n_bad_det")}
    # information: the intermediate refiners, same GT, mask and r unit (the --res grid)
    rec.update(stride_d2_records(fwd, gt_r, corr["valid"], scale))
    rec["res"] = [int(R_h), int(R_w)]
    return rec


def f1_summarize(records: list[dict]) -> dict:
    used = [r for r in records if r.get("verified")]
    out = {"pairs_total": len(records), "pairs_used": len(used)}
    for name in ("rendered", "continuous"):
        tot = D2Stats()
        by_t: dict[float, D2Stats] = {}
        for r in used:
            s = D2Stats.from_record(r[name])
            tot.merge(s)
            by_t.setdefault(r["flow_target"], D2Stats()).merge(s)
        summ = tot.summary()
        summ["by_flow_target"] = {
            f"{t:g}": {
                "n": st.n,
                "median_d2_estimate": st.quantile_estimate((st.n + 1) // 2),
                "mean_d2": st.sum_d2 / st.n if st.n else None,
            }
            for t, st in sorted(by_t.items())
        }
        summ["n_valid_gt"] = sum(r[f"{name}_counts"]["n_valid"] for r in used)
        summ["n_bad_det"] = sum(r[f"{name}_counts"]["n_bad_det"] for r in used)
        out[name] = summ
    # information, not gated: stride 1 (the gate's numbers) and the intermediate refiners
    strides = {}
    for s in (1, *F1_INFO_STRIDES):
        key = "rendered" if s == 1 else f"rendered_s{s}"
        have = [r for r in used if key in r]
        st = D2Stats()
        for r in have:
            st.merge(D2Stats.from_record(r[key]))
        strides[f"refiner_{s}"] = stride_summary(st, s, len(have))
    out["strides"] = strides
    out["gate"] = "rendered"
    out["PASS"] = out["rendered"]["gate_pass"]
    return out


def f1_text(summary: dict, meta: dict) -> str:
    g = summary["rendered"]
    lines = [
        "F1 calibration of untrained romav2 2.0.1",
        f"setting {meta['setting']}  checkpoint {meta['checkpoint']}",
        f"pairs used {summary['pairs_used']} of {summary['pairs_total']} (flow_target > 0)",
        f"GT-valid pixels {g['n_valid_gt']}, with |r| < 8 px: {g['n']} (det <= 0 dropped: "
        f"{g['n_bad_det']})",
        f"median d2 {g['median_d2_estimate']:.4g} (histogram estimate; chi2_2: 1.386), "
        f"gate [{F1_MEDIAN_RANGE[0]}, {F1_MEDIAN_RANGE[1]}] -> "
        + ("PASS" if summary["PASS"] else "FAIL"),
        f"mean d2 {g['mean_d2']:.4g} (chi2_2: 2, truncated lower)",
        f"P(d2 <= 2.30) {g['frac_d2_le_2.30']:.4f} (0.683)   "
        f"P(d2 <= 5.99) {g['frac_d2_le_5.99']:.4f} (0.95)",
        "",
        "reliability: predicted std det(P)^(-1/4) vs RMS |r| / sqrt 2 (px at the match grid)",
        f"{'sigma bin':>14} {'n':>12} {'mean pred':>10} {'empirical':>10}",
    ]
    for b in g["reliability"]:
        lo, hi = b["sigma_bin"]
        mp = "-" if b["mean_pred_sigma_px"] is None else f"{b['mean_pred_sigma_px']:.3f}"
        em = "-" if b["rms_r_over_sqrt2_px"] is None else f"{b['rms_r_over_sqrt2_px']:.3f}"
        lines.append(f"{f'[{lo:g}, {hi:g})':>14} {b['n']:>12} {mp:>10} {em:>10}")
    lines += ["", "per flow target (rendered GT): n, median d2, mean d2"]
    for t, b in g["by_flow_target"].items():
        mean = "-" if b["mean_d2"] is None else f"{b['mean_d2']:.4g}"
        lines.append(f"  {t:>6} px  {b['n']:>11}  {b['median_d2_estimate']:.4g}  {mean}")
    c = summary["continuous"]
    lines += [
        "",
        "information only, GT = continuous reprojection (not the rendered pixel): "
        f"median d2 {c['median_d2_estimate']:.4g}, mean {c['mean_d2']:.4g}, "
        f"P(d2 <= 2.30) {c['frac_d2_le_2.30']:.4f}, n {c['n']}",
        "",
        "information only, per refiner (rendered GT, |r| < 8 px at the match grid): median "
        "d2 with r in match-grid pixels; the same if P were in the stride's own grid (/ s^2)",
    ]
    for name, st in summary.get("strides", {}).items():
        lines.append(
            f"  {name:>9}: n {st['n']:>11}  median {st['median_d2_model_grid_px']:.4g}  "
            f"mean {st['mean_d2_model_grid_px']:.4g}  own-grid median "
            f"{st['median_d2_if_own_grid_unit']:.4g}  ({st['pairs']} pairs)"
        )
    return "\n".join(lines) + "\n"


def f1_main(a) -> int:
    os.environ.setdefault("TORCH_HOME", str(REPO / "external" / "cache"))
    runs, data = Path(a.runs_root), Path(a.data_root)
    out = Path(a.out) if a.out else runs / "geowarp_v2" / "fidelity_f1"
    out.mkdir(parents=True, exist_ok=True)
    tasks = f1_tasks(runs / "holicity_warp" / "manifest.jsonl", a.limit)
    seeds = {r["provenance"]["crop_id"]: r for r in jsonl_records(runs / a.seeds)}
    gtwarp = load_gtwarp()
    model, device, env = build_v2_model(cpu=a.cpu, checkpoint=a.checkpoint)
    setting = apply_probe_setting(model, a.res)
    meta = {
        "gate": "F1",
        "romav2": lib.BASE_TAG,
        "setting": setting,
        "checkpoint": a.checkpoint,
        "checkpoint_weights_sha256": env["checkpoint_weights_sha256"],
        "local_corr": env["local_corr"],
        "max_px": F1_MAX_PX,
        "device": str(device),
        "info_strides": list(F1_INFO_STRIDES),
    }
    check_or_write_meta(out / "f1_meta.json", meta, F1_META_KEYS)
    pairs_path = out / "f1_pairs.jsonl"
    existing = jsonl_records(pairs_path)
    done = {r["pair_id"] for r in existing}
    todo = [t for t in tasks if t["pair_id"] not in done]
    # an earlier run's unverified pairs count too: a rerun must not pass over them
    unverified = sum(not r["verified"] for r in existing)
    if unverified > a.max_unverified:
        raise SystemExit(
            f"{pairs_path} holds {unverified} pair(s) whose per-pixel GT did not reproduce "
            f"exactly (> --max-unverified {a.max_unverified}); F1 stops here"
        )
    print(f"F1: {len(tasks)} pairs selected, {len(todo)} to score, setting {setting}", flush=True)
    cache: dict = {}
    t_start = time.time()
    with pairs_path.open("a", encoding="utf-8") as fh:
        for i, row in enumerate(todo):
            t0 = time.time()
            seed = seeds.get(row["provenance"]["crop_id"])
            if seed is None:
                raise SystemExit(
                    f"{row['pair_id']}: crop {row['provenance']['crop_id']} not in seeds"
                )
            rec = f1_pair(model, gtwarp, row, seed, data, cache)
            rec["secs"] = round(time.time() - t0, 3)
            fh.write(json.dumps(rec) + "\n")
            fh.flush()
            if not rec["verified"]:
                unverified += 1
                print(f"UNVERIFIED {row['pair_id']}: {rec['checks']}", flush=True)
                if unverified > a.max_unverified:
                    raise SystemExit(
                        f"{unverified} pair(s) whose per-pixel GT did not reproduce exactly "
                        f"(> --max-unverified {a.max_unverified}); F1 stops here"
                    )
            if (i + 1) % 25 == 0 or i + 1 == len(todo):
                el = time.time() - t_start
                print(f"  {i + 1}/{len(todo)} pairs, {el / (i + 1):.2f} s/pair", flush=True)
    records = [
        r for r in jsonl_records(pairs_path) if r["pair_id"] in {t["pair_id"] for t in tasks}
    ]
    summary = f1_summarize(records)
    summary["meta"] = meta
    (out / "f1_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    text = f1_text(summary, meta)
    (out / "f1_summary.txt").write_text(text, encoding="utf-8")
    print(text, flush=True)
    return 0 if summary["PASS"] else 1


# =====================================================================================
# F2
# =====================================================================================
def f2_trainer_argv(a) -> list[str]:
    """train_geowarp_v2's recipe command line for F2: F2_RECIPE (round 1's labels, cells,
    MegaDepth pool and item key) with the resolution and micro-batch F2 runs at.
    hypersim_tranches [1, 2]: F2 draws only from replay_megadepth and replay_bmvs, but
    train_geowarp.build_cells constructs the Hypersim cells too; tranches 1 and 2 keep
    that construction independent of the tranche-3 download."""
    return [
        *("--recipe", str(F2_RECIPE), "--run-id", "f2", "--seed", str(a.seed)),
        *("--data-root", a.data_root),
        *("--override", f"ht={a.res}", "--override", f"wt={a.res}"),
        *("--override", f"batch_size={a.batch_size}", "--override", "hypersim_tranches=[1,2]"),
        # F2 is a diagnostic at its own micro-batch, not a round-1 run: the effective-batch rule
        # (64) does not apply, and the bypass is announced and recorded.
        "--allow-effective-batch",
    ]


def f2_summary(acc: dict, n: int, skipped: int, meta: dict) -> dict:
    from geowarp_v2_objective import FAMILIES

    groups = {}
    for g in F2_GROUPS:
        cur, new = acc[("current", g)], acc[("rebuilt", g)]
        rc, rn = cur.r(), new.r()
        groups[g] = {
            "R_current": rc,
            "R_rebuilt": rn,
            "ratio": rn / rc if rc and math.isfinite(rc) else float("nan"),
            "PASS": r_ratio_verdict(rc, rn),
            "mean_norm_current": cur.mean_norm(),
            "rms_dev_current": cur.rms_dev(),
            "mean_norm_rebuilt": new.mean_norm(),
            "rms_dev_rebuilt": new.rms_dev(),
            "R_per_term": {
                f: acc[(f"term:{f}", g)].r()
                for f in FAMILIES
                if acc[(f"term:{f}", g)].mean is not None
            },
        }
    return {
        "gate": "F2",
        "N": n,
        "skipped_nonfinite_loss": skipped,
        "groups": groups,
        "ratio_max": F2_RATIO_MAX,
        "PASS": all(groups[g]["PASS"] for g in F2_GROUPS),
        "meta": meta,
    }


def f2_text(s: dict) -> str:
    lines = [
        "F2 closeness to a stationary point, untrained romav2 2.0.1 (gate: "
        "changelog 2026-10-17 V3)",
        f"N = {s['N']} micro-batches (skipped, non-finite loss: {s['skipped_nonfinite_loss']}); "
        f"R = |mean g| sqrt(N) / RMS |g_k - mean g|; PASS iff R_rebuilt <= {F2_RATIO_MAX} R_current",
    ]
    for g, d in s["groups"].items():
        lines.append(
            f"{g:>13}: R_current {d['R_current']:.4g}  R_rebuilt {d['R_rebuilt']:.4g}  "
            f"ratio {d['ratio']:.4g}  -> {'PASS' if d['PASS'] else 'FAIL'}"
        )
        lines.append(
            "               R per rebuilt term: "
            + "  ".join(f"{k} {v:.4g}" for k, v in d["R_per_term"].items())
        )
    lines.append("F2 " + ("PASS" if s["PASS"] else "FAIL") + f" at N = {s['N']}")
    return "\n".join(lines) + "\n"


def f2_final(summary: dict, n_done: int, n_gate: int, gate: dict | None) -> tuple[dict, bool]:
    """The run's summary after n_done scheduled batches, with the pre-registered verdict
    attached: at n_done = n_gate the summary is the gate; beyond it (an extension) the
    gate's own summary (written when the run passed n_gate) decides and the extended
    numbers are reported next to it; below it (--limit smoke) the verdict of what ran,
    marked incomplete."""
    out = {**summary, "batches_done": n_done, "n_gate": n_gate, "complete": n_done >= n_gate}
    if n_done > n_gate:
        out["gate_summary"] = gate
        passed = bool(gate and gate["PASS"])
    else:
        passed = summary["PASS"]
    out["gate_PASS"] = passed
    return out, passed


def f2_main(a) -> int:
    import geowarp_v2_objective as gobj
    import romatch
    import train_geowarp as v1
    import train_geowarp_v2 as v2t
    import wandb

    runs = Path(a.runs_root)
    out = Path(a.out) if a.out else runs / "geowarp_v2" / "fidelity_f2"
    schedule, n_gate = f2_plan(a.n_per_cell, a.n_batches_max, a.limit)
    out.mkdir(parents=True, exist_ok=True)
    targs = v2t.parse_args(f2_trainer_argv(a))
    targs.cpu_dry = a.cpu  # setup_model accepts a CPU device only then
    if targs.md_scenes != B_MD_SCENES:
        raise SystemExit(f"{F2_RECIPE.name}: md_scenes is not the pre-registered B pool")
    item_key = v1.stream_kw(targs)["item_key"]
    torch.manual_seed(a.seed)
    random.seed(a.seed)
    wandb.init(mode="disabled")
    romatch.RANK = 0
    romatch.LOCAL_RANK = 0
    romatch.GLOBAL_STEP = 0
    romatch.STEP_SIZE = a.batch_size
    romatch.DEBUG_MODE = False

    model, env, device = v2t.setup_model(targs)
    model.train(True)
    n_bn = v1.freeze_bn(model)
    lib.apply_trainable(model, "full")
    g3 = lib.partition_params(model.named_parameters())
    groups = {
        "matcher": [p for _, p in g3["matcher"]],
        "refiners_vgg": [p for _, p in g3["refiners"] + g3["features"]],
    }
    params = groups["matcher"] + groups["refiners_vgg"]
    nm = len(groups["matcher"])
    slices = {"matcher": slice(0, nm), "refiners_vgg": slice(nm, len(params))}

    cfg = gobj.ObjectiveCfg.from_args(targs, attn_weight=1.0)
    rebuilt = gobj.build_objective_v2(cfg)
    current = gobj.build_objective_current(cfg)
    meta = {
        "gate": "F2",
        "romav2": lib.BASE_TAG,
        "res": a.res,
        "seed": a.seed,
        "batch_size": a.batch_size,
        "n_per_cell": a.n_per_cell,
        "n_gate": n_gate,
        "limit": a.limit,
        "recipe": targs.recipe_path,
        "recipe_sha256": targs.recipe_sha256,
        "recipe_overrides": targs.recipe_overrides,
        "md_scenes": targs.md_scenes,
        "item_key": item_key,
        "objective_cfg": {k: getattr(cfg, k) for k in cfg.__dataclass_fields__},
        "label_settings": {k: getattr(targs, k) for k in LABEL_SETTINGS},
        "bn_frozen": n_bn,
        "params": {g: sum(p.numel() for p in ps) for g, ps in groups.items()},
        "code": lib.fingerprint_digest(env["code_sha256"]),
        "local_corr": env["local_corr"],
        "torch_flags": env["torch_flags"],
        "device": str(device),
    }
    # --limit and --n-batches-max only cut or extend the keyed schedule, so a resumed run
    # may extend it; everything that defines a batch or its gradient is pinned
    keys = ("res", "seed", "batch_size", "n_per_cell", "md_scenes", "objective_cfg")
    keys += ("recipe_sha256", "item_key", "label_settings", "code")
    check_or_write_meta(out / "f2_meta.json", meta, keys)
    print(f"F2 meta {json.dumps(meta)}", flush=True)

    # the cells exactly as train_geowarp_v2.build_cells builds them (the recipe's shares)
    ds, _, md_weights, _ = v1.build_cells(targs, dict(targs.shares))
    missing = [c for c in F2_CELLS if c not in ds]
    if missing:
        raise SystemExit(f"F2 needs the cells {missing} (data not found under {a.data_root})")
    kw = dict(batch_size=a.batch_size, seed=a.seed, md_weights=md_weights, item_key=item_key)
    loaders = {c: v1.make_train_loader(c, ds[c], a.workers, **kw) for c in F2_CELLS}

    acc_device = device if a.acc_device == "model" else torch.device("cpu")
    series = ["current", "rebuilt", *(f"term:{f}" for f in gobj.FAMILIES)]
    acc = {
        (s, g): GradWelford([p.shape for p in groups[g]], acc_device)
        for s in series
        for g in groups
    }
    state_path = out / "f2_state.pt"
    log_path = out / "f2_batches.jsonl"
    n_done, skipped = 0, 0
    if state_path.is_file():
        if not a.resume:
            raise SystemExit(f"{state_path} exists; pass --resume to continue or choose --out")
        st = torch.load(state_path, map_location="cpu", weights_only=False)
        for (s, g), w in acc.items():
            w.load_state_dict(st["acc"][f"{s}|{g}"])
        n_done, skipped = int(st["n_done"]), int(st["skipped"])
        kept = [r for r in jsonl_records(log_path) if r["k"] < n_done]
        log_path.write_text("".join(json.dumps(r) + "\n" for r in kept), encoding="utf-8")
        print(f"resumed at batch {n_done}", flush=True)
    for c, done in cell_batches_done(n_done).items():
        loaders[c].sampler.seek(done * a.batch_size)
    iters = {c: iter(loaders[c]) for c in F2_CELLS}

    def save_state() -> None:
        lib.save_atomic(
            {
                "n_done": n_done,
                "skipped": skipped,
                "acc": {f"{s}|{g}": w.state_dict() for (s, g), w in acc.items()},
            },
            state_path,
        )

    gate_path = out / "f2_summary_gate.json"

    def write_summary(path: Path, n: int) -> dict:
        s = f2_summary(acc, acc[("current", "matcher")].n, skipped, meta)
        s["batches_done"] = n
        path.write_text(json.dumps(s, indent=2), encoding="utf-8")
        path.with_suffix(".txt").write_text(f2_text(s), encoding="utf-8")
        return s

    if n_done > len(schedule):
        raise SystemExit(f"{state_path} is at batch {n_done}, beyond this schedule")
    t_start, n_start = time.time(), n_done
    with log_path.open("a", encoding="utf-8") as fh:
        for k, cell, j in schedule[n_done:]:
            t0 = time.time()
            batch = v2t.to_device(next(iters[cell]), device)
            img_A, img_B = v2t.v2_images(batch, check=True)
            preds = lib.forward_train(model, img_A, img_B, b_feats_no_grad=True)
            loss_cur, terms_cur = current(preds, batch)
            bd = rebuilt.breakdown(preds, batch)
            fams = {f: bd.family(f) for f in gobj.FAMILIES}
            loss_new = torch.stack(list(fams.values())).sum()
            rec = {
                "k": k,
                "cell": cell,
                "j": j,
                "loss_current": float(loss_cur.detach()),
                "loss_rebuilt": float(loss_new.detach()),
                "terms_rebuilt": {kk: float(v.detach()) for kk, v in bd.raw.items()},
                "counts_rebuilt": bd.counts,
                "terms_current": terms_cur,
                "grad_norms": {},
            }
            if not (math.isfinite(rec["loss_current"]) and math.isfinite(rec["loss_rebuilt"])):
                skipped += 1
                rec["skipped"] = True
                print(f"SKIP batch {k} ({cell} #{j}): non-finite loss", flush=True)
            else:
                summed: list[torch.Tensor | None] = [None] * len(params)
                jobs = [("current", loss_cur)] + [(f"term:{f}", fams[f]) for f in gobj.FAMILIES]
                for name, loss in jobs:
                    if loss.requires_grad:
                        grads = torch.autograd.grad(
                            loss, params, retain_graph=True, allow_unused=True
                        )
                    else:
                        grads = (None,) * len(params)
                    bad = [
                        i
                        for i, gr in enumerate(grads)
                        if gr is not None and not torch.isfinite(gr).all()
                    ]
                    if bad:  # no save: this batch already reached some accumulators
                        raise SystemExit(
                            f"batch {k} ({cell} #{j}): non-finite gradient of {name} in "
                            f"{len(bad)} tensors; the state on disk is the last periodic save"
                        )
                    for g, sl in slices.items():
                        acc[(name, g)].update(grads[sl])
                        rec["grad_norms"][f"{name}|{g}"] = math.sqrt(
                            sum(float(t.double().pow(2).sum()) for t in grads[sl] if t is not None)
                        )
                    if name.startswith("term:"):
                        summed = [
                            s if gr is None else (gr.detach().clone() if s is None else s + gr)
                            for s, gr in zip(summed, grads, strict=True)
                        ]
                    del grads
                for g, sl in slices.items():
                    acc[("rebuilt", g)].update(summed[sl])
                    rec["grad_norms"][f"rebuilt|{g}"] = math.sqrt(
                        sum(float(t.double().pow(2).sum()) for t in summed[sl] if t is not None)
                    )
                del summed
            del preds, bd, fams, loss_cur, loss_new
            n_done = k + 1
            rec["secs"] = round(time.time() - t0, 3)
            fh.write(json.dumps(rec) + "\n")
            fh.flush()
            if n_done % a.save_every == 0:
                save_state()
            if n_done == n_gate:  # the pre-registered verdict, kept when F2 is extended
                save_state()
                write_summary(gate_path, n_done)
            if n_done % 10 == 0 or n_done == len(schedule):
                per = (time.time() - t_start) / max(n_done - n_start, 1)
                print(f"  {n_done}/{len(schedule)} batches, {per:.2f} s/batch", flush=True)
    save_state()
    gate = json.loads(gate_path.read_text(encoding="utf-8")) if gate_path.is_file() else None
    if n_done > n_gate and gate is None:
        print(f"WARNING {gate_path.name} missing: no gate verdict at N = {n_gate}", flush=True)
    summary, passed = f2_final(
        f2_summary(acc, acc[("current", "matcher")].n, skipped, meta), n_done, n_gate, gate
    )
    (out / "f2_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    text = f2_text(summary)
    if n_done > n_gate and gate is not None:
        text = f2_text(gate) + f"(gate at {n_gate} batches)\n\nextension, reported only:\n" + text
    elif n_done < n_gate:
        text += f"INCOMPLETE: {n_done} of the gate's {n_gate} batches (--limit)\n"
    (out / "f2_summary.txt").write_text(text, encoding="utf-8")
    print(text, flush=True)
    return 0 if passed else 1


# =====================================================================================
# F2 negative controls (f2 --controls)
# =====================================================================================
def _sync(device) -> None:
    if torch.device(device).type == "cuda":
        torch.cuda.synchronize(device)


def f2_controls_main(a) -> int:
    """F2's negative controls on F2's own batches and model setup (the same recipe
    argv, cells, keyed schedule, frozen BN and trainable groups as f2_main), written to
    their own directory: per batch one forward, then one gradient per series of
    control_series_names, each streamed into GradWelford per group. No gate; exit 0
    once the run is written."""
    import geowarp_v2_objective as gobj
    import romatch
    import train_geowarp as v1
    import train_geowarp_v2 as v2t
    import wandb

    runs = Path(a.runs_root)
    out = Path(a.out) if a.out else runs / "geowarp_v2" / "fidelity_f2_controls"
    schedule, n_gate = f2_plan(a.n_per_cell, a.n_batches_max, a.limit)
    out.mkdir(parents=True, exist_ok=True)
    targs = v2t.parse_args(f2_trainer_argv(a))
    targs.cpu_dry = a.cpu  # setup_model accepts a CPU device only then
    if targs.md_scenes != B_MD_SCENES:
        raise SystemExit(f"{F2_RECIPE.name}: md_scenes is not the pre-registered B pool")
    item_key = v1.stream_kw(targs)["item_key"]
    torch.manual_seed(a.seed)
    random.seed(a.seed)
    wandb.init(mode="disabled")
    romatch.RANK = 0
    romatch.LOCAL_RANK = 0
    romatch.GLOBAL_STEP = 0
    romatch.STEP_SIZE = a.batch_size
    romatch.DEBUG_MODE = False

    model, env, device = v2t.setup_model(targs)
    model.train(True)
    n_bn = v1.freeze_bn(model)
    lib.apply_trainable(model, "full")
    g3 = lib.partition_params(model.named_parameters())
    groups = {
        "matcher": [p for _, p in g3["matcher"]],
        "refiners_vgg": [p for _, p in g3["refiners"] + g3["features"]],
    }
    params = groups["matcher"] + groups["refiners_vgg"]
    nm = len(groups["matcher"])
    slices = {"matcher": slice(0, nm), "refiners_vgg": slice(nm, len(params))}

    cfg = gobj.ObjectiveCfg.from_args(targs, attn_weight=1.0)
    evals = control_evaluations(cfg)
    current = gobj.build_objective_current(cfg)
    series = control_series_names()
    meta = {
        "gate": "F2-controls",
        "romav2": lib.BASE_TAG,
        "res": a.res,
        "seed": a.seed,
        "batch_size": a.batch_size,
        "n_per_cell": a.n_per_cell,
        "n_gate": n_gate,
        "limit": a.limit,
        "recipe": targs.recipe_path,
        "recipe_sha256": targs.recipe_sha256,
        "recipe_overrides": targs.recipe_overrides,
        "md_scenes": targs.md_scenes,
        "item_key": item_key,
        "objective_cfg": {k: getattr(cfg, k) for k in cfg.__dataclass_fields__},
        "label_settings": {k: getattr(targs, k) for k in LABEL_SETTINGS},
        "bn_frozen": n_bn,
        "params": {g: sum(p.numel() for p in ps) for g, ps in groups.items()},
        "code": lib.fingerprint_digest(env["code_sha256"]),
        "local_corr": env["local_corr"],
        "torch_flags": env["torch_flags"],
        "device": str(device),
        "controls": {
            "variants": CONTROL_VARIANTS,
            "groups": CONTROL_GROUP,
            "factor": CONTROL_FACTOR,
            "warp_c": WARP_C,
            "current_terms": list(CURRENT_TERMS),
            "series": series,
        },
    }
    keys = ("res", "seed", "batch_size", "n_per_cell", "md_scenes", "objective_cfg")
    keys += ("recipe_sha256", "item_key", "label_settings", "code", "controls")
    check_or_write_meta(out / "controls_meta.json", meta, keys)
    print(f"F2 controls meta {json.dumps(meta)}", flush=True)

    ds, _, md_weights, _ = v1.build_cells(targs, dict(targs.shares))
    missing = [c for c in F2_CELLS if c not in ds]
    if missing:
        raise SystemExit(f"F2 needs the cells {missing} (data not found under {a.data_root})")
    kw = dict(batch_size=a.batch_size, seed=a.seed, md_weights=md_weights, item_key=item_key)
    loaders = {c: v1.make_train_loader(c, ds[c], a.workers, **kw) for c in F2_CELLS}

    acc_device = device if a.acc_device == "model" else torch.device("cpu")
    acc = {
        (s, g): GradWelford([p.shape for p in groups[g]], acc_device)
        for s in series
        for g in groups
    }
    state_path = out / "controls_state.pt"
    log_path = out / "controls_batches.jsonl"
    gate_path = out / "controls_summary_gate.json"
    n_done, skipped = 0, 0
    if state_path.is_file():
        if not a.resume:
            raise SystemExit(f"{state_path} exists; pass --resume to continue or choose --out")
        st = torch.load(state_path, map_location="cpu", weights_only=False)
        for (s, g), w in acc.items():
            w.load_state_dict(st["acc"][f"{s}|{g}"])
        n_done, skipped = int(st["n_done"]), int(st["skipped"])
        kept = [r for r in jsonl_records(log_path) if r["k"] < n_done]
        log_path.write_text("".join(json.dumps(r) + "\n" for r in kept), encoding="utf-8")
        print(f"resumed at batch {n_done}", flush=True)
    for c, done in cell_batches_done(n_done).items():
        loaders[c].sampler.seek(done * a.batch_size)
    iters = {c: iter(loaders[c]) for c in F2_CELLS}
    reference = f2_gate_reference(
        runs / "geowarp_v2" / "fidelity_f2" / "f2_summary_gate.json", meta
    )

    def save_state() -> None:
        lib.save_atomic(
            {
                "n_done": n_done,
                "skipped": skipped,
                "acc": {f"{s}|{g}": w.state_dict() for (s, g), w in acc.items()},
            },
            state_path,
        )

    def summary(n: int) -> dict:
        table, stats = controls_r_table(acc)
        s = controls_summary(table, acc[(series[0], "matcher")].n, skipped, meta, reference)
        s |= {"stats": stats, "batches_done": n, "n_gate": n_gate, "complete": n >= n_gate}
        return s

    def write(path: Path, s: dict, text: str) -> None:
        path.write_text(json.dumps(s, indent=2), encoding="utf-8")
        path.with_suffix(".txt").write_text(text, encoding="utf-8")

    if n_done > len(schedule):
        raise SystemExit(f"{state_path} is at batch {n_done}, beyond this schedule")
    t_start, n_start = time.time(), n_done
    with log_path.open("a", encoding="utf-8") as fh:
        for k, cell, j in schedule[n_done:]:
            t0 = time.time()
            batch = v2t.to_device(next(iters[cell]), device)
            img_A, img_B = v2t.v2_images(batch, check=True)
            preds = lib.forward_train(model, img_A, img_B, b_feats_no_grad=True)
            _sync(device)
            t_fwd = time.time()
            vals, counts = control_terms(evals, preds, batch)
            _, cur = current_term_tensors(current, preds, batch)
            vals |= {f"current|{n}": t for n, t in cur.items()}
            rec = {
                "k": k,
                "cell": cell,
                "j": j,
                "values": {s: float(vals[s].detach()) for s in series},
                "counts": counts,
                "grad_norms": {},
            }
            t_terms = time.time()
            t_grad = t_acc = 0.0
            secs_grad = {}
            if not all(math.isfinite(v) for v in rec["values"].values()):
                skipped += 1
                rec["skipped"] = True
                print(f"SKIP batch {k} ({cell} #{j}): non-finite control term", flush=True)
            else:
                for name in series:
                    ta = time.time()
                    loss = vals[name]
                    if loss.requires_grad:
                        grads = torch.autograd.grad(
                            loss, params, retain_graph=True, allow_unused=True
                        )
                    else:
                        grads = (None,) * len(params)
                    bad = [
                        i
                        for i, gr in enumerate(grads)
                        if gr is not None and not torch.isfinite(gr).all()
                    ]
                    if bad:  # no save: this batch already reached some accumulators
                        raise SystemExit(
                            f"batch {k} ({cell} #{j}): non-finite gradient of {name} in "
                            f"{len(bad)} tensors; the state on disk is the last periodic save"
                        )
                    _sync(device)
                    tb = time.time()
                    for g, sl in slices.items():
                        sub = grads[sl]
                        acc[(name, g)].update(sub)
                        if any(t is not None for t in sub):
                            rec["grad_norms"][f"{name}|{g}"] = math.sqrt(
                                sum(float(t.double().pow(2).sum()) for t in sub if t is not None)
                            )
                    del grads
                    secs_grad[name] = round(tb - ta, 3)
                    t_grad += tb - ta
                    t_acc += time.time() - tb
            del preds, vals, cur
            n_done = k + 1
            rec["secs"] = round(time.time() - t0, 3)
            rec["secs_parts"] = {
                "forward": round(t_fwd - t0, 3),
                "terms": round(t_terms - t_fwd, 3),
                "gradients": round(t_grad, 3),
                "welford": round(t_acc, 3),
            }
            rec["secs_grad"] = secs_grad
            fh.write(json.dumps(rec) + "\n")
            fh.flush()
            if n_done % a.save_every == 0:
                save_state()
            if n_done == n_gate:  # the pre-registered reading, kept when extended
                save_state()
                s = summary(n_done)
                write(gate_path, s, controls_text(s))
            if n_done % 10 == 0 or n_done == len(schedule):
                per = (time.time() - t_start) / max(n_done - n_start, 1)
                print(f"  {n_done}/{len(schedule)} batches, {per:.2f} s/batch", flush=True)
    save_state()
    final = summary(n_done)
    text = controls_text(final)
    if n_done > n_gate and gate_path.is_file():
        gate = json.loads(gate_path.read_text(encoding="utf-8"))
        final["gate_summary"] = gate
        text = (
            controls_text(gate)
            + f"(reading at {n_gate} batches)\n\nextension, reported only:\n"
            + text
        )
    elif n_done < n_gate:
        text += f"INCOMPLETE: {n_done} of the reading's {n_gate} batches (--limit)\n"
    write(out / "controls_summary.json", final, text)
    print(text, flush=True)
    return 0


# =====================================================================================
def parse_args(argv=None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    sub = ap.add_subparsers(dest="gate", required=True)

    f1 = sub.add_parser("f1", help="calibration on the HoliCity warp ladder (romav2 venv)")
    f1.add_argument("--runs-root", default=str(default_runs_root()))
    f1.add_argument("--data-root", default=str(default_data_root()))
    f1.add_argument("--seeds", default="holicity_test/inputs.jsonl", help="under --runs-root")
    f1.add_argument("--out", default="", help="default: <runs-root>/geowarp_v2/fidelity_f1")
    f1.add_argument("--res", type=int, default=640, help="match() lr resolution")
    f1.add_argument("--checkpoint", default=None, help="GeoWarp v2 checkpoint (default: untrained)")
    f1.add_argument("--limit", type=int, default=None, help="first N pairs (CPU smoke)")
    f1.add_argument("--max-unverified", type=int, default=0)
    f1.add_argument("--cpu", action="store_true", help="hide the GPU (smoke)")

    f2 = sub.add_parser("f2", help="stationarity on MegaDepth + BlendedMVS (WSL trainer env)")
    f2.add_argument("--data-root", default=str(default_data_root()))
    f2.add_argument("--runs-root", default=str(default_runs_root()), help="output only")
    f2.add_argument("--out", default="", help="default: <runs-root>/geowarp_v2/fidelity_f2")
    f2.add_argument("--res", type=int, default=640)
    f2.add_argument(
        "--n-per-cell", type=int, default=100, help="the gate: 2 x this batches (pre-registered)"
    )
    f2.add_argument(
        "--n-batches-max",
        type=int,
        default=None,
        help="schedule length (default 2 x --n-per-cell); larger extends a finished F2 with "
        "--resume along the same keyed streams (800 = 400 per replay cell); the gate "
        "verdict stays the one at 2 x --n-per-cell",
    )
    f2.add_argument("--batch-size", type=int, default=2)
    f2.add_argument("--seed", type=int, default=0)
    f2.add_argument("--limit", type=int, default=None, help="first N scheduled batches (smoke)")
    f2.add_argument("--workers", type=int, default=0, help="loader workers per cell")
    f2.add_argument("--save-every", type=int, default=25)
    f2.add_argument(
        "--acc-device",
        choices=("model", "cpu"),
        default="model",
        help="where the running means live (cpu: about 2.4 GB of RAM, slower)",
    )
    f2.add_argument("--resume", action="store_true")
    f2.add_argument("--cpu", action="store_true", help="hide the GPU (smoke)")
    f2.add_argument(
        "--controls",
        action="store_true",
        help="the negative controls (changelog 2026-10-17 17:45 (b)) instead of the gate, "
        "on the same batches; default --out <runs-root>/geowarp_v2/fidelity_f2_controls",
    )
    a = ap.parse_args(argv)
    if a.res % 16:
        raise SystemExit("--res must be a multiple of 16")
    return a


def main(argv=None) -> int:
    a = parse_args(argv)
    if a.cpu and os.environ.get("CUDA_VISIBLE_DEVICES") != "-1":
        raise SystemExit("--cpu must be given on the command line (it hides the GPU at import)")
    if a.cpu and torch.cuda.is_available():
        raise SystemExit("--cpu but CUDA is still visible; refusing to touch the GPU")
    if a.gate == "f1":
        return f1_main(a)
    return f2_controls_main(a) if a.controls else f2_main(a)


if __name__ == "__main__":
    raise SystemExit(main())
