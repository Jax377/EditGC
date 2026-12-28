"""EPE against ground-truth flow: the shrinkage guard of the v2 fine-tune.

A uniform reduction in every predicted displacement can improve the appearance
floors without changing the rank order. Endpoint error compares predicted and true
motion directly. It is reported separately from the step selection rule.

Populations (pairs are model-independent; each model reads the same list).
  hypersim   300 DEV native pairs, configs/epe_hypersim_dev_pairs.json (--build-pairs): the
             five DEV volumes ai_001/006/011/016/021, strides 1 and 2, 30 per volume and
             stride, seed 0, drawn from the HypersimPairs index after a 10 % covisibility
             screen (VISIBLE share on a 112 x 112 grid, as geowarp_sens_visibility's plan).
             GT from the training label path (SceneIO.geometry: per-scene K_eff and R_eff,
             keyframe guard, planar depth) through covis_strata(bounds="exact", nearest
             depth); covisible = the VISIBLE stratum. Possibly in v2's pretraining
             (Hypersim scenes with index < 50), so only paired deltas are read.
  holicity   the warp ladder runs/holicity_warp/manifest.jsonl, negatives with flow_target
             > 0 (1,734 pairs). Each pair is rebuilt and verified as the F1 calibration does
             (geowarp_v2_fidelity: dolly_poses, solve_alpha_for_flow, rendered_correspondence;
             the re-rendered image equals the stored PNG bit for bit, alpha and severity equal
             the manifest's strings); an unverified pair stops the run (--max-unverified 0).
             The rule reads the CONTINUOUS reprojection; covisible = the splat shows A's pixel
             in B; the rendered (integer) correspondence fills the *_rend columns, information
             only (clarification 3).
  scannetpp  the ScanNet++ exam negatives (runs/scannetpp_exam/manifest.jsonl, pinned by
             sha256; 439 pairs, 20 exam scenes, rungs 20 to 320 px). GT through the eval
             adapter's own functions (gconbench.data.scannetpp: PINHOLE K from nerfstudio
             transforms_undistorted, COLMAP world-to-camera poses, mesh ray-cast planar Z at
             native resolution) and covis_strata's depth test; holes (no mesh) and
             anonymised pixels of A, and of B at the landing, are not covisible. Banded by
             the pair's true flow at 640: rung 20 (13 to 27 px) reaches into [8, 20].

Units and grids.
  The warp is read on the model's own operating grid: RoMa v2 at 640 x 640 unpooled
  (gconbench.metrics.romav2_native: geowarp_v2_lib.v1_layout, v1_oob on, the probe's path);
  r3_s2000 (RoMa v1, context only) at its coarse 560 grid. The GT is evaluated at the same
  grid centres x_n = -1 + (2i + 1) / G, which sit at native position X = W (x_n + 1) / 2
  (pixel i spans [i, i + 1), the W/2 convention of covis_strata and K_eff): each centre is
  reprojected exactly with the depth of its nearest native pixel (grid_sample nearest).
  HoliCity's K is integer-centred (gtwarp), so its principal point is shifted by +0.5 px into
  that convention; covisibility and the rendered flow are read at the same nearest pixel.
  EPE is in native pixels of image A: a normalized displacement converts by W/2 in x and by
  H/2 in y, separately (Audit D anisotropy). A and B must have the same size.

Per pair (columns; *_rend repeats them against the rendered GT on holicity).
  n_covis, covis_frac  covisible grid centres and their share of the grid;
  true_med_px          median |true flow| over covisible centres;
  epe_med              median EPE over all covisible centres (the flag statistic);
  epe_med_conf         median EPE over covisible centres with certainty > 0.5, with
  coverage_conf        the confident share of the covisible centres quoted;
  frac_epe_lt1         share of covisible centres with EPE < 1 px;
  shrink, n_shrink     median over covisible centres with |true flow| >= 0.5 px of
                       <d_pred, d_true> / |d_true|^2 (1 = no shrinkage, < 1 = shrinkage).
  shrink_ls            information: least-squares scale sum <d_pred, d_true> / sum |d_true|^2
                       over covisible centres with |true flow| >= 0.5 px and
                       |d_pred - d_true| < 8 px; shrink_ls_inlier is the inlier share.
  shrink_ls_all        information: the same with no |true flow| threshold (inliers over all
                       covisible centres); shrink_ls_all_inlier its inlier share.

Bands, per pair (clarification 2): < 3, [3, 8), [8, 20], > 20 px. holicity by flow_target
(the rung; the measured median overshoots it by up to 4 %), hypersim and scannetpp by the
pair's true_med_px at the reference grid (640), stored in the pair list.

Aggregation (--compare). Per population and band (and "all"), the median over pairs of each
statistic, paired against the reference on the pair_ids both hold with finite values. The CI
the flag reads comes from a paired CLUSTER bootstrap (readout amendment 2026-11-16): B = 3000
draws of whole clusters with replacement (the scene for Hypersim and ScanNet++, the source
crop for HoliCity, whose rungs share one image), a fresh default_rng(0) per (population, band,
statistic); pairs inside a scene or crop are not independent, so the pair bootstrap
(geowarp_select.paired_delta, same B and seed) is too narrow and is kept as information
(lo_pair, hi_pair). The reference is untrained RoMa v2 2.0.1 at 640, identified by its sidecar
rather than by its tag.

Flag rule (fixed 2026-11-14; read on seed 3 at the shipped step, seeds 4 and 5 quoted):
per population and band with at least 30 pairs, flag the comparison if the paired median of
the band's EPE statistic is WORSE than the reference (CI above 0) or the paired median of its
shrink statistic is LOWER (CI below 0). The statistics per (population, band) are
FLAG_READING, fixed 2026-11-15 from the smoke: HoliCity < 3
reads epe_med_rend and shrink_ls_rend, [3, 8) and [8, 20] epe_med and shrink_ls_all, > 20
epe_med and shrink; Hypersim epe_med and shrink.

CPU calibration readout (--from-probe-csv, no GPU). From probe score CSVs: per negative
pair with flow_target > 0, the ratio of disp_med_conf and of disp_med_top25 (normalized) to
warp_magnitude (px), converted with W/2 and with H/2; per run and band (by flow_target) the
median ratio, its bias (median - 1) and MAD. Square images make the conversion exact; on
non-square images the two columns bound it. Round probe CSVs (runs/geowarp_v2/) are refused
until the round decision is recorded (--round-decision-recorded).

Outputs. runs/geowarp/epe_<tag>.csv (+ .meta.json sidecar; a resume with another setup is
refused), epe_summary.csv (one row per tag), epe_paired_<ref>.csv and the flag readout
from --compare.

Usage (main environment, repository root):
  python scripts/geowarp_epe.py --build-pairs                         # CPU
  python scripts/geowarp_epe.py --score --model v2raw                 # reference, GPU
  python scripts/geowarp_epe.py --score --model v2ckpt --checkpoint <ckpt> --round-decision-recorded
  python scripts/geowarp_epe.py --score --model r3                    # context, GPU
  python scripts/geowarp_epe.py --compare --ref-tag romav2_201_raw640 --tags <tag3> <tag4> <tag5>
  python scripts/geowarp_epe.py --from-probe-csv <csv> [...] --round-decision-recorded
"""

# ruff: noqa: E402  (imports follow the CUDA_VISIBLE_DEVICES guard)
from __future__ import annotations

import os
import sys

CPU_MODES = (
    "--build-pairs",
    "--index-band-counts",
    "--add-topups",
    "--from-probe-csv",
    "--choose-reading",
    "--compare",
    "--summary",
)
if __name__ == "__main__" and any(m in sys.argv for m in CPU_MODES):
    # "-1", not "": on Windows an empty value deletes the variable and the GPU stays visible
    os.environ["CUDA_VISIBLE_DEVICES"] = "-1"

import argparse
import csv
import hashlib
import json
import random
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

# pandas BEFORE torch and geowarp_sens_visibility: that module runs torch ops at import, and
# a pandas.read_csv after that dies natively (exit 139, Windows, measured 2026-11-14);
# imported first, the same calls run clean.
import pandas as pd
import torch

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))
sys.path.insert(0, str(REPO / "scripts" / "training"))

import geowarp_sens_common as C  # noqa: N812
import geowarp_sens_visibility as V  # noqa: N812
from gconbench.scorer.maps import ROMAV2_BASE_SHA256, V2_RAW_TAG, V2_RES

# ----------------------------------------------------------------------------- fixed rules
CERT_THRESH = 0.5  # "confident": overlap > 0.5 (C.CERT_THRESH)
SHRINK_MIN_PX = 0.5  # the shrinkage ratio reads pixels with |true flow| >= 0.5 px
LS_INLIER_PX = 8.0  # least-squares scales: inliers |d_pred - d_true| < 8 px (F1's mask)
EPE_LT_PX = 1.0
BANDS = ("lt3", "3to8", "8to20", "gt20")
FLAG_MIN_PAIRS = 30
# (EPE statistic, shrink statistic) the flag reads per (population, band): the reference-only criterion applied to the smoke and fixed here;
# test_flag_mapping_equals_the_smoke_reading_choice pins it to epe_reading_choice.json.
FLAG_READING = {
    ("holicity", "lt3"): ("epe_med_rend", "shrink_ls_rend"),
    ("holicity", "3to8"): ("epe_med", "shrink_ls_all"),
    ("holicity", "8to20"): ("epe_med", "shrink_ls_all"),
    ("holicity", "gt20"): ("epe_med", "shrink"),
    ("hypersim", "lt3"): ("epe_med", "shrink"),
    ("hypersim", "3to8"): ("epe_med", "shrink"),
    ("hypersim", "8to20"): ("epe_med", "shrink"),
    ("hypersim", "gt20"): ("epe_med", "shrink"),
}
DEFAULT_FLAG_READING = ("epe_med", "shrink")  # continuous-GT populations (scannetpp)


def flag_reading(population: str, band: str) -> tuple[str, str]:
    return FLAG_READING.get((population, band), DEFAULT_FLAG_READING)


BOOT_SEED = 0
CLUSTER_COL = "scene"  # Hypersim and ScanNet++ scene, HoliCity source crop (amendment 2026-11-16)
N_PER_CELL = 30
STRIDES = (1, 2)
PAIR_SEED = 0
MIN_VIS_FRAC = 0.10
SCREEN_GRID = (112, 112)
REF_GRID = (V2_RES, V2_RES)  # the band key of hypersim pairs is read here
V1_GRID = (C.GRID, C.GRID)
PAIRS_JSON = REPO / "configs" / "epe_hypersim_dev_pairs.json"
HOLICITY_MANIFEST = C.RUNS_ROOT / "holicity_warp" / "manifest.jsonl"
HOLICITY_SEEDS = C.RUNS_ROOT / "holicity_test" / "inputs.jsonl"
OUT_DIR = C.RUNS_ROOT / "geowarp"
# ScanNet++ exam (scripts/build_scannetpp_exam.py): 591 rows, 439 negatives, 20 scenes
SCANNETPP_EXAM_MANIFEST = C.RUNS_ROOT / "scannetpp_exam" / "manifest.jsonl"
SCANNETPP_EXAM_SHA256 = "53cdcc13b58c8970fc34dcc09dad133e762c762f1452cc97a92c58d9355a2cea"  # Rebuilt after correcting the pixel convention
# The exam scenes only. They are in no RoMa v2 recipe (ScanNet++ cells 0.0), but r3_s2000
# DID train on them, and so did the experimental camera scorers; the final
# scorer heads train on no ScanNet++ pair (configs/scannetpp_eval_qc.json, update of
# 2026-11-22). ScanNet++ rows carry SCANNETPP_NOTE and r3's rows there are on its own
# training scenes (context only). The records written before 2026-11-22 carry the older
# note text "... in r3_s2000 and scorer training".
SCANNETPP_SLICES = ("exam",)
SCANNETPP_NOTE = (
    "exam scene: not in v2 training; in r3_s2000 training and in earlier scorer "
    "experiments, not in the final scorer heads"
)
FULL_SIZES = {"hypersim": 300, "holicity": 1734, "scannetpp": 439}  # pairs per full run
PRETRAIN_NOTE = "possibly in v2 pretraining (ADR 0008: Hypersim scenes with index < 50)"
GT_VERSION = "issue20-2026-11-14"  # bump when the GT path changes; the sidecar pins it
STAT_KEYS = (
    "n_covis",
    "covis_frac",
    "true_med_px",
    "epe_med",
    "epe_med_conf",
    "coverage_conf",
    "frac_epe_lt1",
    "shrink",
    "n_shrink",
    "shrink_ls",
    "shrink_ls_inlier",
    "shrink_ls_all",
    "shrink_ls_all_inlier",
)
REPORT_STATS = (
    "epe_med",
    "epe_med_conf",
    "coverage_conf",
    "frac_epe_lt1",
    "shrink",
    # information: least-squares scales and the
    # rendered-GT columns, so the smoke's reference can settle the HoliCity < 3 px reading
    "shrink_ls",
    "shrink_ls_all",
    "epe_med_rend",
    "shrink_rend",
    "shrink_ls_rend",
    "shrink_ls_all_rend",
)
ID_KEYS = (
    "pair_id",
    "population",
    "tag",
    "scene",
    "cam",
    "frame_a",
    "frame_b",
    "stride",
    "flow_target",
    "band",
    "w",
    "h",
    "grid",
    "note",
)
FIELDS = [
    *ID_KEYS,
    *STAT_KEYS,
    *(f"{k}_rend" for k in STAT_KEYS),
    "secs_wait",
    "secs_total",
]


# ============================================================================ numerics
def grid_centres(gh: int, gw: int) -> np.ndarray:
    """(gh, gw, 2) normalized (x, y) cell centres, float64, exactly the points covis_strata
    projects (float32 linspace cast to double, as romatch's get_gt_warp builds them)."""
    return V._grid_points(gh, gw, torch.float32).double().reshape(gh, gw, 2).numpy()


def norm_to_px(d: np.ndarray, w: int, h: int) -> np.ndarray:
    """Normalized displacement -> native px: x by W/2, y by H/2 (never one shared factor)."""
    return np.asarray(d, dtype=np.float64) * np.array([w / 2.0, h / 2.0])


def pred_disp_px(warp, cert, w: int, h: int, tol: float = 1e-5):
    """A->B displacement (gh, gw, 2) in native px of A and certainty (gh, gw), float64,
    from the v1 layout warp (1, gh, 2 gw, 4) whose A half is (A grid, matched B).

    Refuses a warp whose A-grid columns are not the pixel-centre grid. Both wrappers build
    that grid themselves (romatch's matcher, geowarp_v2_lib.v1_layout), so this catches a
    layout error (halves or channels swapped), not the coordinate convention; that one is
    pinned by the GT tests and by romav2's and romatch's own grid code."""
    warp = warp.detach().cpu().double().numpy() if torch.is_tensor(warp) else np.asarray(warp)
    cert = cert.detach().cpu().double().numpy() if torch.is_tensor(cert) else np.asarray(cert)
    _, gh, gw2, four = warp.shape
    gw = gw2 // 2
    if four != 4 or gw2 != 2 * gw:
        raise ValueError(f"warp {warp.shape} is not the v1 layout (1, H, 2W, 4)")
    ab = warp[0, :, :gw].astype(np.float64)
    off = np.abs(ab[..., :2] - grid_centres(gh, gw)).max()
    if off > tol:
        raise ValueError(f"the A half is not the pixel-centre grid (max offset {off:.2e})")
    return norm_to_px(ab[..., 2:] - ab[..., :2], w, h), cert[0, :, :gw].astype(np.float64)


def _median(x: np.ndarray) -> float:
    return float(np.median(x)) if x.size else float("nan")


def epe_stats(d_pred_px, d_true_px, covis, cert, suffix: str = "") -> dict[str, float]:
    """The per-pair statistics (module docstring) over the covisible grid centres."""
    covis = np.asarray(covis, dtype=bool)
    d_pred = np.asarray(d_pred_px, dtype=np.float64)
    d_true = np.where(covis[..., None], np.asarray(d_true_px, dtype=np.float64), 0.0)
    err = np.linalg.norm(d_pred - d_true, axis=-1)
    mag = np.linalg.norm(d_true, axis=-1)
    n = int(covis.sum())
    conf = covis & (np.asarray(cert) > CERT_THRESH)
    sm = covis & (mag >= SHRINK_MIN_PX)
    ratio = (d_pred * d_true).sum(-1)[sm] / mag[sm] ** 2
    dot = (d_pred * d_true).sum(-1)
    inl = err < LS_INLIER_PX
    m_ls = sm & inl  # |d_true| >= 0.5 px and inlier
    m_all = covis & inl  # information: no |d_true| threshold (see the docstring)
    out = {
        "n_covis": n,
        "covis_frac": n / covis.size,
        "true_med_px": _median(mag[covis]),
        "epe_med": _median(err[covis]),
        "epe_med_conf": _median(err[conf]),
        "coverage_conf": float(conf.sum() / n) if n else float("nan"),
        "frac_epe_lt1": float((err[covis] < EPE_LT_PX).mean()) if n else float("nan"),
        "shrink": _median(ratio),
        "n_shrink": int(sm.sum()),
        "shrink_ls": _ls_scale(dot, mag, m_ls),
        "shrink_ls_inlier": float(m_ls.sum() / sm.sum()) if sm.any() else float("nan"),
        "shrink_ls_all": _ls_scale(dot, mag, m_all),
        "shrink_ls_all_inlier": float(m_all.sum() / n) if n else float("nan"),
    }
    return {f"{k}{suffix}": v for k, v in out.items()}


def _ls_scale(dot: np.ndarray, mag: np.ndarray, m: np.ndarray) -> float:
    """Least-squares scale s = sum <d_pred, d_true> / sum |d_true|^2 over the mask m: the s
    that minimises sum |d_pred - s d_true|^2. It averages the per-pixel rounding of an
    integer-rendered flow out, where the per-pixel median ratio does not. Measured on
    synthetic fields (tests): within 0.02 of 1 for a model that tracks the rounded field
    and for a smooth one, once true flows spread over more than one pixel (rung 2, mixed
    0.3 to 5 px). Near the 0.5 px rung the |d_true| >= 0.5 threshold keeps exactly the
    pixels that rounded up to 1 px, so a model tracking the splat reads about 1.85 against
    the continuous GT; without the threshold (shrink_ls_all) about 1.07."""
    den = float((mag[m] ** 2).sum())
    return float(dot[m].sum()) / den if den > 0 else float("nan")


def band_of(mag_px: float) -> str:
    """< 3, [3, 8), [8, 20], > 20 px (clarification 2)."""
    m = float(mag_px)
    if not np.isfinite(m):
        return "nan"
    if m < 3:
        return "lt3"
    if m < 8:
        return "3to8"
    if m <= 20:
        return "8to20"
    return "gt20"


def band_key(population: str, flow_target: float | None, true_med_px: float) -> float:
    """holicity: the rung; every other population: the pair's median true flow."""
    if population == "holicity":
        return float(flow_target)
    return float(true_med_px)


# ============================================================================ ground truth
def depth_truth(depth_a, depth_b, t_1to2, k_a, k_b, grid) -> dict:
    """covis_strata (exact bounds, nearest depth) at the model grid: true flow in native px
    of A, the VISIBLE mask and the landing in normalized B coordinates. Depths are planar Z
    at native resolution in the W/2 pixel convention of K; 0 marks no geometry."""
    h, w = np.asarray(depth_a).shape
    if np.asarray(depth_b).shape != (h, w):
        raise ValueError("A and B must have the same size (EPE is in native px of A)")
    strata, gt = V.covis_strata(
        depth_a, depth_b, t_1to2, k_a, k_b, grid=tuple(grid), bounds="exact"
    )
    d_n = gt.astype(np.float64) - grid_centres(*grid)
    return {"d_true_px": norm_to_px(d_n, w, h), "covis": strata == V.VISIBLE, "w": w, "h": h,
            "gt_warp": gt}  # fmt: skip


def hypersim_truth(depth_a, depth_b, t_1to2, k, grid) -> dict:
    """Hypersim: depth_truth with the scene's K_eff for both frames."""
    return depth_truth(depth_a, depth_b, t_1to2, k, k, grid)


def scannetpp_truth(depth_a, depth_b, t_1to2, k, grid, mask_a=None, mask_b=None) -> dict:
    """ScanNet++: mesh depth (NaN where the mesh has no surface, made 0 = no geometry, so it
    is never covisible), depth_truth with the undistorted pinhole K (W/2 convention: cx = W/2,
    the convention of camera_rays and of the SIFT screen). Anonymised pixels are not
    covisible: A's at the grid centre's nearest pixel, B's at the landing's nearest pixel."""
    da = np.nan_to_num(np.asarray(depth_a, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    db = np.nan_to_num(np.asarray(depth_b, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    tr = depth_truth(da, db, t_1to2, k, k, grid)
    covis = tr["covis"].copy()
    if mask_a is not None:
        covis &= np.asarray(mask_a, dtype=bool).reshape(-1)[nearest_index(da.shape, grid)]
    if mask_b is not None:
        mb = torch.as_tensor(np.asarray(mask_b, dtype=np.float64))
        land = torch.as_tensor(tr["gt_warp"].reshape(-1, 2), dtype=torch.float64)
        covis &= V._sample(mb, land, "nearest").numpy().reshape(tuple(grid)) > 0.5
    tr["covis"] = covis
    return tr


def nearest_index(shape_hw: tuple[int, int], grid) -> np.ndarray:
    """(gh, gw) flat index of the native pixel each grid centre reads with grid_sample
    nearest: the same lookup covis_strata (_project) uses for depth."""
    h, w = shape_hw
    field = torch.arange(h * w, dtype=torch.float64).reshape(h, w)
    pts = V._grid_points(*grid, torch.float32).double()
    return V._sample(field, pts, "nearest").numpy().astype(np.int64).reshape(grid)


def _rt4(rt) -> np.ndarray:
    m = np.eye(4)
    m[:3] = np.asarray(rt, dtype=np.float64)
    return m


def holicity_truth(corr: dict, depth, k, rt_src, rt_a, grid) -> dict:
    """HoliCity GT at the model grid (clarification 3).

    Continuous: each grid centre reprojected exactly through V._project (bounds exact) with
    the depth of its nearest native pixel; gtwarp's integer-centred K becomes the W/2
    convention by cx + 0.5, cy + 0.5. Covisible: the splat shows that nearest pixel in B
    (corr["valid"]). Rendered (information): rint(u) - p of that pixel."""
    depth = np.asarray(depth)
    h, w = depth.shape
    gh, gw = grid
    k_edge = np.asarray(k, dtype=np.float64).copy()
    k_edge[0, 2] += 0.5
    k_edge[1, 2] += 0.5
    t = _rt4(rt_a) @ np.linalg.inv(_rt4(rt_src))
    safe = np.nan_to_num(depth.astype(np.float64), nan=0.0, posinf=0.0, neginf=0.0)
    p = V._project(safe, safe, t, k_edge, k_edge, (gh, gw), "nearest", "exact")
    pts = grid_centres(gh, gw)
    x_px = w * (pts[..., 0] + 1) / 2
    y_px = h * (pts[..., 1] + 1) / 2
    u = p["u"].numpy().reshape(gh, gw)
    v = p["v"].numpy().reshape(gh, gw)
    d_cont = np.stack((u - x_px, v - y_px), axis=-1)
    idx = nearest_index((h, w), grid)
    covis = np.asarray(corr["valid"]).reshape(-1)[idx]
    if not np.isfinite(d_cont[covis]).all():
        raise ValueError("a covisible grid centre has no finite reprojection")
    ui = np.asarray(corr["ui"], dtype=np.float64).reshape(-1)[idx]
    vi = np.asarray(corr["vi"], dtype=np.float64).reshape(-1)[idx]
    d_rend = np.stack((ui - idx % w, vi - idx // w), axis=-1)
    return {"d_true_px": d_cont, "d_rend_px": d_rend, "covis": covis, "w": w, "h": h}


# ============================================================================ pair draw
def volume_of(scene: str) -> str:
    return scene[:6]  # "ai_001_002" -> "ai_001"


def hypersim_pair_id(scene: str, cam: str, a: int, b: int) -> str:
    return f"epe_hs_{scene}_{cam}_{a:04d}_{b:04d}"


def draw_pairs(cands, screen, seed=PAIR_SEED, n_per_cell=N_PER_CELL, strides=STRIDES,
               min_vis=MIN_VIS_FRAC):  # fmt: skip
    """Per (volume, stride): the candidates in sorted order, shuffled by
    random.Random(f"{seed}:{volume}:stride{s}"), screened in that order until n_per_cell
    pass (screen(c) = covisible share >= min_vis). Returns (pairs, per-cell counts)."""
    cells: dict[tuple[str, int], list] = {}
    for c in cands:
        scene, cam, a, b = c
        if b - a in strides:
            cells.setdefault((volume_of(scene), b - a), []).append(tuple(c))
    pairs: list[dict] = []
    stats: dict = {}
    for vol in sorted({v for v, _ in cells}):
        for s in strides:
            pool = sorted(cells.get((vol, s), []))
            random.Random(f"{seed}:{vol}:stride{s}").shuffle(pool)
            picked, tried = [], 0
            for scene, cam, a, b in pool:
                tried += 1
                frac = float(screen((scene, cam, a, b)))
                if frac >= min_vis:
                    picked.append(
                        {
                            "pair_id": hypersim_pair_id(scene, cam, a, b),
                            "scene": scene,
                            "volume": vol,
                            "cam": cam,
                            "frame_a": a,
                            "frame_b": b,
                            "stride": s,
                            "vis_frac_screen": frac,
                        }
                    )
                    if len(picked) == n_per_cell:
                        break
            if len(picked) < n_per_cell:
                raise ValueError(
                    f"{vol} stride {s}: only {len(picked)} of {len(pool)} candidates pass the "
                    f"{min_vis:.0%} covisibility screen, {n_per_cell} needed"
                )
            stats.setdefault(vol, {})[str(s)] = {
                "candidates": len(pool),
                "screened": tried,
                "rejected": tried - len(picked),
                "picked": len(picked),
            }
            pairs += picked
    return pairs, stats


def _scene_ios(scenes) -> dict:
    return {s: V.SceneIO(s) for s in scenes}


def hypersim_candidates(ios: dict) -> list[tuple[str, str, int, int]]:
    """The HypersimPairs index (keyframe guard applied) restricted to strides 1 and 2.
    SceneIO's loader indexes strides (1, 2, 4); an (a, a + s) entry exists iff both frames
    pass the guard, so the s in {1, 2} entries equal a strides=(1, 2) index exactly."""
    return sorted(
        (sc, cam, a, b) for io in ios.values() for sc, cam, a, b in io.ds.index if b - a in STRIDES
    )


def build_pair_list(out: Path, seed: int = PAIR_SEED) -> dict:
    """Draw the 300 Hypersim pairs, read their band at the reference grid, check GT parity
    against romatch at 640 and 560, and write the list (CPU)."""
    assert not torch.cuda.is_available(), "pair list build is CPU only (CUDA_VISIBLE_DEVICES=-1)"
    scenes = C.hypersim_dev_scenes()
    vols = sorted({volume_of(s) for s in scenes})
    if vols != [v.rstrip("_") for v in C.DEV_VOLUMES]:
        raise SystemExit(f"DEV volumes on disk {vols} != {C.DEV_VOLUMES}")
    ios = _scene_ios(scenes)
    cands = hypersim_candidates(ios)
    t0 = time.time()

    def screen(c):
        sc, cam, a, b = c
        da, db, kk, t = ios[sc].geometry(cam, a, b)
        st, _ = V.covis_strata(da, db, t, kk, kk, grid=SCREEN_GRID)
        return float((st == V.VISIBLE).mean())

    pairs, stats = draw_pairs(cands, screen, seed=seed)
    print(f"drew {len(pairs)} pairs from {len(cands)} candidates in {time.time() - t0:.0f} s")
    parity = {"640": 0, "560": 0}
    for i, p in enumerate(pairs):
        annotate_at_ref_grid(ios[p["scene"]], p)
        for g in parity:
            parity[g] += p[f"romatch_mismatch_{g}"]
        if (i + 1) % 25 == 0:
            print(
                f"  {i + 1}/{len(pairs)} pairs read at 640 ({time.time() - t0:.0f} s)", flush=True
            )
    counts = {b: sum(p["band"] == b for p in pairs) for b in (*BANDS, "nan")}
    doc = {
        "_doc": (
            "Issue 20 Hypersim DEV native pairs (scripts/geowarp_epe.py --build-pairs). "
            "Model-independent; written before any checkpoint is scored. band = per-pair "
            "median |true flow| over covisible centres of the 640 grid, native px of A."
        ),
        "rule": {
            "seed": seed,
            "n_per_cell": N_PER_CELL,
            "strides": list(STRIDES),
            "min_vis_frac": MIN_VIS_FRAC,
            "screen_grid": list(SCREEN_GRID),
            "shuffle": "random.Random(f'{seed}:{volume}:stride{s}') over the sorted cell",
            "band_grid": list(REF_GRID),
            "band_edges_px": "< 3, [3, 8), [8, 20], > 20",
        },
        "gt_version": GT_VERSION,
        "note": PRETRAIN_NOTE,
        "volumes": vols,
        "scenes": scenes,
        "cells": stats,
        "band_counts": counts,
        "romatch_parity_mismatch_total": parity,
        "pairs": pairs,
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(doc, indent=1) + "\n", encoding="utf-8")
    print(f"wrote {out}: band counts {counts}, romatch parity mismatches {parity}")
    return doc


def index_band_counts(out: Path) -> dict:
    """Information for a band-stratified draw: every candidate's covisible share on the 112
    screen grid and its median true flow on the 640 band grid (the list's band key),
    counted per band among those passing the screen."""
    assert not torch.cuda.is_available(), "CPU only (CUDA_VISIBLE_DEVICES=-1)"
    ios = _scene_ios(C.hypersim_dev_scenes())
    rows = []
    t0 = time.time()
    for i, (sc, cam, a, b) in enumerate(hypersim_candidates(ios)):
        da, db, kk, t = ios[sc].geometry(cam, a, b)
        st, _ = V.covis_strata(da, db, t, kk, kk, grid=SCREEN_GRID)
        vis = float((st == V.VISIBLE).mean())
        tr = hypersim_truth(da, db, t, kk, REF_GRID)
        s = epe_stats(tr["d_true_px"], tr["d_true_px"], tr["covis"], np.ones(REF_GRID))
        rows.append((sc, cam, a, b, vis, s["true_med_px"]))
        if (i + 1) % 500 == 0:
            print(f"  {i + 1} candidates ({time.time() - t0:.0f} s)", flush=True)
    passed = [r for r in rows if r[4] >= MIN_VIS_FRAC]
    counts: dict = {}
    for r in passed:
        key = (volume_of(r[0]), r[3] - r[2], band_of(r[5]))
        counts[key] = counts.get(key, 0) + 1
    doc = {
        "candidates": len(rows),
        "passed_screen": len(passed),
        "per_band": {b: sum(band_of(r[5]) == b for r in passed) for b in (*BANDS, "nan")},
        "per_volume_stride_band": {f"{v}|{s}|{b}": n for (v, s, b), n in sorted(counts.items())},
        "rows": rows,
    }
    out.write_text(json.dumps(doc) + "\n", encoding="utf-8")
    print(f"wrote {out}: {doc['per_band']}")
    return doc


LOW_BANDS = ("lt3", "3to8", "8to20")
N_TOPUP = 30
TOPUP_RULE = (
    "the 300 drawn pairs are Hypersim's > 20 px band. Per low "
    "band (< 3, [3, 8), [8, 20]): if the full DEV index (strides 1 and 2) holds >= 30 pairs "
    "that pass the 10 % screen (112 grid) with their band read at 640, 30 are added "
    "(field 'topup'): per-volume quotas as even as the band allows (round robin over the "
    "sorted volumes), within a volume the sorted candidates shuffled by "
    "random.Random(f'{seed}:{volume}:topup:{band}'), seed 0. Fewer than 30: no top-up, the "
    "band is HoliCity-only for the flag."
)


def even_quota(avail: dict[str, int], n: int) -> dict[str, int]:
    """n picks over the keys as evenly as their availability allows: round robin, one pick
    per key and round, over the sorted keys that still have candidates."""
    if sum(avail.values()) < n:
        raise ValueError(f"only {sum(avail.values())} candidates for {n} picks")
    quota = dict.fromkeys(sorted(avail), 0)
    left = n
    while left:
        for k in quota:
            if left and quota[k] < avail[k]:
                quota[k] += 1
                left -= 1
    return quota


def draw_topup(rows, band: str, seed: int = PAIR_SEED, n: int = N_TOPUP,
               min_vis: float = MIN_VIS_FRAC) -> list[dict]:  # fmt: skip
    """Top-up pairs of one low band from a full-index scan. rows: (scene, cam, a, b,
    vis_frac on the screen grid, true_med_px on the band grid). [] if fewer than n pass."""
    pool: dict[str, list] = {}
    for sc, cam, a, b, vis, med in rows:
        if vis >= min_vis and band_of(med) == band:
            pool.setdefault(volume_of(sc), []).append((sc, cam, int(a), int(b), vis, med))
    if sum(len(v) for v in pool.values()) < n:
        return []
    quota = even_quota({v: len(c) for v, c in pool.items()}, n)
    picks = []
    for vol in sorted(pool):
        cands = sorted(pool[vol])
        random.Random(f"{seed}:{vol}:topup:{band}").shuffle(cands)
        for sc, cam, a, b, vis, med in cands[: quota[vol]]:
            picks.append(
                {
                    "pair_id": hypersim_pair_id(sc, cam, a, b),
                    "scene": sc,
                    "volume": vol,
                    "cam": cam,
                    "frame_a": a,
                    "frame_b": b,
                    "stride": b - a,
                    "vis_frac_screen": vis,
                    "true_med_px_index_scan": med,
                    "topup": band,
                }
            )
    return picks


def annotate_at_ref_grid(io, p: dict) -> dict:
    """covis share, median true flow and band at 640, and the romatch parity at 640 and 560."""
    da, db, kk, t = io.geometry(p["cam"], p["frame_a"], p["frame_b"])
    tr = hypersim_truth(da, db, t, kk, REF_GRID)
    s = epe_stats(tr["d_true_px"], tr["d_true_px"], tr["covis"], np.ones(REF_GRID))
    p["covis_frac_640"] = s["covis_frac"]
    p["true_med_px_640"] = s["true_med_px"]
    p["band"] = band_of(s["true_med_px"])
    for g in ("640", "560"):
        p[f"romatch_mismatch_{g}"] = V.romatch_parity_mismatch(
            da, db, t, kk, kk, grid=(int(g), int(g))
        )
    return p


def add_topups(path: Path, index_json: Path, seed: int = PAIR_SEED) -> dict:
    """Amend the drawn list with the low-band top-ups (TOPUP_RULE), CPU. The 300 drawn pairs
    are kept unchanged. The scan must cover exactly the current candidate index."""
    assert not torch.cuda.is_available(), "CPU only (CUDA_VISIBLE_DEVICES=-1)"
    doc = json.loads(path.read_text(encoding="utf-8"))
    if "topups" in doc or any("topup" in p for p in doc["pairs"]):
        raise SystemExit(f"{path} already holds top-ups")
    scan = json.loads(index_json.read_text(encoding="utf-8"))
    ios = _scene_ios(doc["scenes"])
    cands = hypersim_candidates(ios)
    if sorted(tuple(r[:4]) for r in scan["rows"]) != [tuple(c) for c in cands]:
        raise SystemExit(f"{index_json} does not cover exactly the {len(cands)} candidates")
    passed = [r for r in scan["rows"] if r[4] >= MIN_VIS_FRAC]
    index_counts = {b: sum(band_of(r[5]) == b for r in passed) for b in (*BANDS, "nan")}
    have = {p["pair_id"] for p in doc["pairs"]}
    topups = {}
    for band in LOW_BANDS:
        picks = draw_topup(scan["rows"], band, seed=seed)
        for p in picks:
            if p["pair_id"] in have:
                raise SystemExit(f"top-up {p['pair_id']} is already in the list")
            annotate_at_ref_grid(ios[p["scene"]], p)
            if p["band"] != band:
                raise SystemExit(f"{p['pair_id']}: band {p['band']} at 640 != scan band {band}")
        doc["pairs"] += picks
        topups[band] = {
            "index_count_after_screen": index_counts[band],
            "added": len(picks),
            "per_volume": {v: sum(p["volume"] == v for p in picks) for v in doc["volumes"]},
            "flag_population": "hypersim and holicity" if picks else "holicity only",
        }
        print(f"{band}: {index_counts[band]} in the index after the screen, {len(picks)} added")
    doc["topup_rule"] = TOPUP_RULE
    doc["topups"] = topups
    doc["index_scan"] = {
        "candidates": len(cands),
        "passed_screen": len(passed),
        "band_counts_after_screen": index_counts,
    }
    doc["band_counts"] = {b: sum(p["band"] == b for p in doc["pairs"]) for b in (*BANDS, "nan")}
    for g in ("640", "560"):
        doc["romatch_parity_mismatch_total"][g] = sum(
            p[f"romatch_mismatch_{g}"] for p in doc["pairs"]
        )
    path.write_text(json.dumps(doc, indent=1) + "\n", encoding="utf-8")
    print(
        f"wrote {path}: band counts {doc['band_counts']}, parity {doc['romatch_parity_mismatch_total']}"
    )
    return doc


def content_sha256(doc: dict) -> str:
    """sha256 of the parsed list (sorted keys, no whitespace), so a checkout with other line
    endings or indentation pins the same list in the sidecars."""
    canon = json.dumps(doc, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    return hashlib.sha256(canon.encode("utf-8")).hexdigest()


def load_pair_list(path: Path = PAIRS_JSON) -> tuple[list[dict], str]:
    """(pairs, sha256 of the file). Refuses a list drawn under another rule: 300 drawn pairs
    plus, once added, 0 or 30 top-up pairs per low band."""
    raw = path.read_bytes()
    doc = json.loads(raw)
    r = doc["rule"]
    want = (PAIR_SEED, N_PER_CELL, list(STRIDES), MIN_VIS_FRAC, list(REF_GRID))
    got = (r["seed"], r["n_per_cell"], r["strides"], r["min_vis_frac"], r["band_grid"])
    if got != want or doc.get("gt_version") != GT_VERSION:
        raise SystemExit(f"{path}: drawn under {got} / {doc.get('gt_version')}, expected {want}")
    pairs = doc["pairs"]
    drawn = [p for p in pairs if "topup" not in p]
    if len({p["pair_id"] for p in pairs}) != len(pairs) or len(drawn) != 300:
        raise SystemExit(f"{path}: {len(drawn)} drawn pairs (300 expected) or duplicated pair_ids")
    for band, info in doc.get("topups", {}).items():
        got_n = sum(p.get("topup") == band and p["band"] == band for p in pairs)
        if got_n != info["added"] or got_n not in (0, N_TOPUP):
            raise SystemExit(f"{path}: top-up {band} holds {got_n} pairs, header {info['added']}")
    if any(doc["romatch_parity_mismatch_total"].values()):
        raise SystemExit(f"{path}: GT parity against romatch failed at build time")
    return pairs, content_sha256(doc)


# ============================================================================ populations
class UnverifiedError(Exception):
    """A HoliCity pair whose GT did not reproduce exactly."""


@dataclass
class Job:
    pair_id: str
    meta: dict
    images: object  # () -> (PIL A, PIL B)
    truth: object  # (grid) -> dict


class HypersimPopulation:
    name = "hypersim"

    def __init__(self, pairs: list[dict]) -> None:
        self.pairs = pairs
        self.ios: dict = {}

    def _io(self, scene: str):
        if scene not in self.ios:
            self.ios[scene] = V.SceneIO(scene)
        return self.ios[scene]

    def jobs(self, limit: int | None = None):
        from PIL import Image

        for p in self.pairs[:limit] if limit else self.pairs:
            io = self._io(p["scene"])
            sc, cam, a, b = p["scene"], p["cam"], p["frame_a"], p["frame_b"]

            def images(io=io, cam=cam, a=a, b=b):
                return Image.fromarray(io.image(cam, a)), Image.fromarray(io.image(cam, b))

            def truth(grid, io=io, cam=cam, a=a, b=b):
                da, db, kk, t = io.geometry(cam, a, b)
                return hypersim_truth(da, db, t, kk, grid)

            meta = {
                "population": self.name,
                "scene": sc,
                "cam": cam,
                "frame_a": a,
                "frame_b": b,
                "stride": b - a,
                "flow_target": "",
                "band": p["band"],
                "note": PRETRAIN_NOTE,
            }
            yield Job(p["pair_id"], meta, images, truth)


class HoliCityPopulation:
    """The warp ladder's negatives with flow_target > 0, rebuilt and verified as F1."""

    name = "holicity"

    def __init__(self, manifest: Path = HOLICITY_MANIFEST, seeds: Path = HOLICITY_SEEDS) -> None:
        import geowarp_v2_fidelity as fid

        self.fid = fid
        self.gtwarp = fid.load_gtwarp()
        rows = fid.jsonl_records(manifest)
        self.rows = [
            r
            for r in rows
            if r["provenance"].get("control_polarity") == "negative"
            and float(r["provenance"]["flow_target"]) > 0
        ]
        self.seeds = {r["provenance"]["crop_id"]: r for r in fid.jsonl_records(seeds)}
        self._crop: dict = {}

    def _scene(self, row: dict) -> dict:
        from PIL import Image

        crop = row["provenance"]["crop_id"]
        if self._crop.get("crop") != crop:
            seed = self.seeds.get(crop)
            if seed is None:
                raise SystemExit(f"{row['pair_id']}: crop {crop} not in the seeds")
            if row["input"]["path"] != seed["input"]["path"]:
                raise SystemExit(f"{row['pair_id']}: input is not the seed crop")
            depth = np.load(C.DATA_ROOT / seed["geometry"]["depth_gt"]["path"])
            cam = seed["geometry"]["camera"]
            k, rt_src, rt_dst = self.fid.dolly_poses(depth, cam["K"], cam["Rt"])
            rgb = np.asarray(Image.open(C.DATA_ROOT / seed["input"]["path"]).convert("RGB"))
            self._crop = {"crop": crop, "depth": depth, "k": k, "rt_src": rt_src,
                          "rt_dst": rt_dst, "rgb": rgb}  # fmt: skip
        return self._crop

    def rebuild(self, row: dict) -> tuple[dict, dict]:
        """(scene, corr + rt_a) after F1's four checks; raises UnverifiedError otherwise."""
        from PIL import Image

        sc = self._scene(row)
        prov = row["provenance"]
        g = self.gtwarp
        target = float(prov["flow_target"])
        alpha = g.solve_alpha_for_flow(
            sc["depth"], sc["k"], sc["rt_src"], sc["rt_dst"], target, stride=self.fid.SOLVER_STRIDE
        )
        if alpha is None:
            raise UnverifiedError(f"{row['pair_id']}: target {target} unreachable on re-solve")
        rt_a = g.interpolate_pose(sc["rt_src"], sc["rt_dst"], alpha)
        warped, stats = g.warp_severity(sc["rgb"], sc["depth"], sc["k"], sc["rt_src"], rt_a)
        corr = self.fid.rendered_correspondence(g, sc["depth"], sc["k"], sc["rt_src"], rt_a)
        stored = np.asarray(Image.open(C.DATA_ROOT / row["output"]["path"]).convert("RGB"))
        checks = {
            "image_equal": bool(np.array_equal(warped, stored)),
            "writer_render_equal": bool(
                np.array_equal(self.fid.render_from_writer(sc["rgb"], corr["writer"]), warped)
            ),
            "alpha_equal": f"{alpha:.4f}" == prov["alpha"],
            "severity_equal": f"{stats['median_flow_px']:.4f}" == prov["severity"],
        }
        if not all(checks.values()):
            raise UnverifiedError(f"{row['pair_id']}: {checks}")
        return sc, {"corr": corr, "rt_a": rt_a}

    def jobs(self, limit: int | None = None):
        from PIL import Image

        for row in self.rows[:limit] if limit else self.rows:
            prov = row["provenance"]
            flow_target = float(prov["flow_target"])

            def images(row=row):
                return (
                    Image.open(C.DATA_ROOT / row["input"]["path"]).convert("RGB"),
                    Image.open(C.DATA_ROOT / row["output"]["path"]).convert("RGB"),
                )

            def truth(grid, row=row):
                sc, rb = self.rebuild(row)
                return holicity_truth(rb["corr"], sc["depth"], sc["k"], sc["rt_src"],
                                      rb["rt_a"], grid)  # fmt: skip

            meta = {
                "population": self.name,
                "scene": prov["crop_id"],
                "cam": "",
                "frame_a": "",
                "frame_b": "",
                "stride": "",
                "flow_target": flow_target,
                "band": band_of(band_key(self.name, flow_target, float("nan"))),
                "note": "",
            }
            yield Job(row["pair_id"], meta, images, truth)


class ScanNetPPPopulation:
    """The ScanNet++ exam negatives (flow_target > 0; identity anchors are exact by
    construction), from the manifest pinned by its sha256.

    GT through the eval adapter's own path (gconbench.data.scannetpp): load_scene (PINHOLE
    K from nerfstudio transforms_undistorted, COLMAP world-to-camera extrinsics), the
    anonymisation masks, and render_depth (mesh ray cast, planar Z, NaN without surface) at
    native resolution for A and B; then scannetpp_truth (covis_strata's depth test). The
    adapter's own ladder label (gtwarp.reproject on a 1/4-res render) only selected the
    pairs and is not reused as GT. Bands by the pair's median |true flow| over covisible
    centres of the 640 grid, whatever grid the model reads."""

    name = "scannetpp"

    def __init__(
        self, manifest: Path = SCANNETPP_EXAM_MANIFEST, expect_sha256: str = SCANNETPP_EXAM_SHA256
    ) -> None:
        raw = Path(manifest).read_bytes()
        self.sha256 = hashlib.sha256(raw).hexdigest()
        if self.sha256 != expect_sha256:
            raise SystemExit(
                f"{manifest}: sha256 {self.sha256} is not the ScanNet++ exam manifest "
                f"({expect_sha256})"
            )
        rows = [json.loads(x) for x in raw.decode("utf-8").splitlines() if x.strip()]
        slices = {r["provenance"].get("slice") for r in rows}
        if not slices <= set(SCANNETPP_SLICES):
            raise SystemExit(f"{manifest}: slices {sorted(map(str, slices))} are not exam scenes")
        self.rows = [
            r
            for r in rows
            if r["source_id"] == "scannetpp_pairs" and float(r["provenance"]["flow_target"]) > 0
        ]
        self._scenes: dict = {}

    def scene(self, scene_id: str) -> dict:
        from gconbench.data.scannetpp import MESH_REL, load_scene

        if scene_id not in self._scenes:
            sd = C.DATA_ROOT / "scannetpp" / "data" / scene_id
            sc = load_scene(sd)
            self._scenes = {scene_id: {"scene": sc, "frames": {f.name: f for f in sc.frames},
                                       "mesh": sd / MESH_REL}}  # fmt: skip
        return self._scenes[scene_id]

    def geometry(self, row: dict):
        """(depth_a, depth_b, T_1to2, K, mask_a, mask_b) at native resolution."""
        from gconbench.data.scannetpp import anon_valid_mask, render_depth

        pv = row["provenance"]
        s = self.scene(pv["scene"])
        sc, fa, fb = s["scene"], s["frames"][pv["frame_a"]], s["frames"][pv["frame_b"]]
        w, h = sc.width, sc.height
        da = render_depth(s["mesh"], sc.k, fa.t_wc, w, h)
        db = da if fb.name == fa.name else render_depth(s["mesh"], sc.k, fb.t_wc, w, h)
        t = np.eye(4) if fb.name == fa.name else fb.t_wc @ np.linalg.inv(fa.t_wc)
        return da, db, t, sc.k, anon_valid_mask(fa.mask, h, w), anon_valid_mask(fb.mask, h, w)

    def jobs(self, limit: int | None = None):
        from PIL import Image

        for row in self.rows[:limit] if limit else self.rows:
            pv = row["provenance"]

            def images(row=row):
                s = self.scene(row["provenance"]["scene"])
                fa = s["frames"][row["provenance"]["frame_a"]]
                fb = s["frames"][row["provenance"]["frame_b"]]
                return Image.open(fa.image).convert("RGB"), Image.open(fb.image).convert("RGB")

            def truth(grid, row=row):
                geo = self.geometry(row)
                tr = scannetpp_truth(*geo[:4], tuple(grid), mask_a=geo[4], mask_b=geo[5])
                ref = tr if tuple(grid) == REF_GRID else scannetpp_truth(
                    *geo[:4], REF_GRID, mask_a=geo[4], mask_b=geo[5])  # fmt: skip
                mag = np.linalg.norm(ref["d_true_px"], axis=-1)[ref["covis"]]
                tr["band"] = band_of(float(np.median(mag)) if mag.size else float("nan"))
                return tr

            meta = {
                "population": self.name,
                "scene": pv["scene"],
                "cam": "",
                "frame_a": pv["frame_a"],
                "frame_b": pv["frame_b"],
                "stride": "",
                "flow_target": float(pv["flow_target"]),
                "band": "",
                "note": SCANNETPP_NOTE,
            }
            yield Job(row["pair_id"], meta, images, truth)


# ============================================================================ models
def check_reference_meta(meta: dict) -> None:
    """The reference is untrained romav2 2.0.1 at 640 by its sidecar."""
    if meta.get("kind") != "raw" or meta.get("weights_sha256") is not None:
        raise ValueError("reference is not untrained romav2 (kind raw, no weights hash)")
    if meta.get("base_sha256") != ROMAV2_BASE_SHA256:
        raise ValueError("reference base weights are not romav2 2.0.1 (sha256 1557dec0...)")
    if meta.get("res") != V2_RES:
        raise ValueError(f"reference resolution {meta.get('res')} is not {V2_RES}")
    if meta.get("grid") != "native":
        raise ValueError("reference warp was not read on the native grid")
    if meta.get("v1_oob") is not True:
        raise ValueError("reference was not read with v1_oob on")


class V1Model:
    """RoMa v1 (r3_s2000, context only) behind submit/collect, on its coarse 560 grid."""

    def __init__(self, device: str) -> None:
        V.check_torch_globals("before model load")
        self.model = C.load_model("r3", device)
        V.check_torch_globals("after model load")
        self.device = device
        self._pending = None

    def submit(self, im_a, im_b) -> None:
        self._pending = (im_a, im_b)

    def collect(self):
        im_a, im_b = self._pending
        self._pending = None
        return C.match(self.model, im_a, im_b, self.device)

    def close(self) -> None:
        pass


def open_model(name: str, checkpoint: str | None, device: str | None):
    """(model with submit/collect/close, tag, grid, sidecar meta)."""
    if name == "r3":
        from gconbench.utils.device import resolve_device

        dev = resolve_device(device)
        meta = {"kind": "v1", "tag": "r3_s2000_v1_560", "res": C.GRID, "grid": "native",
                "checkpoint": str(C.R3_CKPT), "device": dev}  # fmt: skip
        return V1Model(dev), meta["tag"], V1_GRID, meta
    from gconbench.metrics.romav2_native import RomaV2NativeProducer
    from gconbench.scorer import maps as M  # noqa: N812

    if name == "v2raw":
        if checkpoint:
            raise SystemExit("--model v2raw takes no --checkpoint")
        info = M.v2_info(V2_RAW_TAG)
    elif name == "v2ckpt":
        if not checkpoint:
            raise SystemExit("--model v2ckpt needs --checkpoint")
        info = M.v2_info(M.register_v2_finetune(checkpoint))
    else:
        raise SystemExit(f"unknown --model {name}")
    prod = RomaV2NativeProducer(info, device)
    h = prod.ready
    meta = {
        "kind": info.kind,
        "tag": info.tag,
        "res": info.res,
        "grid": h["grid"],
        "v1_oob": h["v1_oob"],
        "base_sha256": h["base_sha256"],
        "weights_sha256": h["weights_sha256"],
        "model_kind": h["model_kind"],
        "setting": h["setting"],
        "checkpoint": info.checkpoint,
        "run_id": info.run_id,
        "step": info.step,
        "device": str(prod.device).split(":")[0],
    }
    return prod, info.tag, (info.res, info.res), meta


# ============================================================================ scoring
def _fmt(v):
    if isinstance(v, float):
        return "nan" if not np.isfinite(v) else f"{v:.6f}"
    return v


def check_sidecar(out_csv: Path, meta: dict) -> None:
    side = out_csv.with_suffix(".meta.json")
    if side.is_file():
        old = json.loads(side.read_text(encoding="utf-8"))
        if old != meta:
            diff = {k: (old.get(k), meta.get(k)) for k in set(old) | set(meta)
                    if old.get(k) != meta.get(k)}  # fmt: skip
            raise SystemExit(f"{out_csv}: sidecar differs, refusing to append: {diff}")
    elif out_csv.is_file() and out_csv.stat().st_size:
        raise SystemExit(f"{out_csv} exists without its sidecar; move it aside")
    else:
        out_csv.parent.mkdir(parents=True, exist_ok=True)
        side.write_text(json.dumps(meta, indent=1) + "\n", encoding="utf-8")


def score(model, tag: str, grid, populations, out_csv: Path, limit, max_unverified: int) -> dict:
    V.repair_csv(out_csv, FIELDS)
    app = C.CsvAppender(out_csv, FIELDS)
    n_done = n_new = unverified = 0
    t_run = time.time()
    per_pop: dict[str, list] = {}  # name -> [pairs scored, wall seconds]
    try:
        for pop in populations:
            t_pop, n_pop = time.time(), n_new
            for job in pop.jobs(limit):
                if job.pair_id in app.done:
                    n_done += 1
                    continue
                t0 = time.time()
                im_a, im_b = job.images()
                model.submit(im_a, im_b)
                try:
                    tr = job.truth(grid)
                except UnverifiedError as exc:
                    model.collect()
                    unverified += 1
                    print(f"UNVERIFIED {exc}", flush=True)
                    if unverified > max_unverified:
                        raise SystemExit(
                            f"{unverified} pair(s) whose GT did not reproduce exactly "
                            f"(> --max-unverified {max_unverified}); stopping"
                        ) from exc
                    continue
                t1 = time.time()
                warp, cert = model.collect()
                t_wait = time.time() - t1
                if (im_a.size != im_b.size) or (im_a.size != (tr["w"], tr["h"])):
                    raise SystemExit(f"{job.pair_id}: image sizes differ from the GT's")
                d_px, c = pred_disp_px(warp, cert, tr["w"], tr["h"])
                row = {"pair_id": job.pair_id, "tag": tag, **job.meta}
                row.update(w=tr["w"], h=tr["h"], grid=grid[0])
                if "band" in tr:  # scannetpp: banded by its true flow at 640
                    row["band"] = tr["band"]
                row.update(epe_stats(d_px, tr["d_true_px"], tr["covis"], c))
                if "d_rend_px" in tr:
                    row.update(epe_stats(d_px, tr["d_rend_px"], tr["covis"], c, "_rend"))
                row["secs_wait"] = t_wait
                row["secs_total"] = time.time() - t0
                app.write({k: _fmt(v) for k, v in row.items()})
                n_new += 1
                if n_new % 25 == 0:
                    app.flush()
                    el = time.time() - t_run
                    print(f"  {pop.name}: {n_new} scored, {el / n_new:.2f} s/pair", flush=True)
            per_pop[pop.name] = [n_new - n_pop, time.time() - t_pop]
    finally:
        app.close()
    wall = time.time() - t_run
    print(
        f"{tag}: {n_new} pairs scored ({n_done} already done) in {wall / 60:.2f} min, "
        f"{wall / max(n_new, 1):.2f} s/pair, {unverified} unverified",
        flush=True,
    )
    full_min = 0.0
    for name, (n, secs) in per_pop.items():
        if n:
            full_min += secs / n * FULL_SIZES.get(name, 0) / 60
            print(f"  {name}: {n} pairs, {secs / n:.3f} s/pair (wall, GT overlapped)", flush=True)
    print(f"  extrapolated full run (pairs only, no model load): {full_min:.1f} min", flush=True)
    return {"scored": n_new, "skipped": n_done, "wall_s": wall, "unverified": unverified}


# ============================================================================ aggregation
def read_scores(path: Path):

    df = pd.read_csv(path, dtype={"pair_id": str, "band": str})
    return df.set_index("pair_id")


def _cluster_index_draw(groups: list[np.ndarray], rng) -> np.ndarray:
    """One cluster-bootstrap draw: as many clusters as there are, drawn with replacement,
    each bringing ALL its pair indices (a cluster is never split)."""
    pick = rng.integers(0, len(groups), len(groups))
    return np.concatenate([groups[j] for j in pick])


def cluster_paired_delta(av, bv, clusters, fn=np.median, b: int = 3000, seed: int = BOOT_SEED):
    """(delta, lo, hi, n_clusters): fn(b) - fn(a) over the paired values and its 95 % CI from
    a paired CLUSTER bootstrap: B draws of whole
    clusters with replacement, a fresh default_rng(seed). NaN CI with fewer than 5 pairs or
    fewer than 2 clusters (the pair bootstrap's own minimum is 5 pairs)."""
    av, bv = np.asarray(av, dtype=np.float64), np.asarray(bv, dtype=np.float64)
    clusters = np.asarray(clusters).astype(str)
    uniq, inv = np.unique(clusters, return_inverse=True)
    groups = [np.flatnonzero(inv == g) for g in range(len(uniq))]
    if len(av) == 0:
        return float("nan"), float("nan"), float("nan"), 0
    d = float(fn(bv) - fn(av))
    if len(av) < 5 or len(groups) < 2:
        return d, float("nan"), float("nan"), len(groups)
    rng = np.random.default_rng(seed)
    draws = np.empty(b)
    for i in range(b):
        idx = _cluster_index_draw(groups, rng)
        draws[i] = fn(bv[idx]) - fn(av[idx])
    lo, hi = np.percentile(draws, [2.5, 97.5])
    return d, float(lo), float(hi), len(groups)


def paired_table(
    ref,
    oth,
    stats=REPORT_STATS,
    b: int = 3000,
    seed: int = BOOT_SEED,
    allow_cross_grid: bool = False,
    cluster_col: str = CLUSTER_COL,
):
    """Rows (population, band, stat, n, n_clusters, ref_median, oth_median, delta, lo, hi,
    lo_pair, hi_pair): the paired median delta oth - ref per population and band (+ "all"),
    joined on pair_id, both finite. lo/hi (what the flag reads) come from the paired cluster
    bootstrap over ``cluster_col`` (the scene; HoliCity's scene column is the source crop),
    lo_pair/hi_pair from the pair bootstrap geowarp_select.paired_delta (information). Each
    cell has a fresh default_rng(seed) for each of the two.

    Ground-truth identity: band always; true_med_px and n_covis on the same grid. Rows read
    on another model grid (r3 at 560 against v2 at 640) are refused unless
    allow_cross_grid: their GT cannot be fingerprinted and they are context, not verdict."""

    import geowarp_select as S  # noqa: N812

    if b != S.B:
        raise SystemExit(f"geowarp_select.B is {S.B}, the rule fixes {b}")
    if cluster_col not in ref.columns:
        raise ValueError(f"the reference rows have no {cluster_col!r} column (the clusters)")
    common = ref.index.intersection(oth.index)
    same_grid = (
        "grid" not in ref.columns
        or (ref.loc[common, "grid"].astype(str) == oth.loc[common, "grid"].astype(str)).all()
    )
    if not same_grid and not allow_cross_grid:
        raise ValueError("reference and candidate were read on different model grids")
    gt_cols = ["true_med_px"] + [c for c in ("n_covis",) if c in ref.columns and c in oth.columns]
    same_gt = (ref.loc[common, "band"] == oth.loc[common, "band"]).all() and (
        not same_grid
        or all(
            np.allclose(ref.loc[common, c], oth.loc[common, c], rtol=1e-6, atol=1e-6)
            for c in gt_cols
        )
    )
    if not same_gt:
        raise ValueError("reference and candidate rows differ in their ground truth")
    rows = []
    for pop in sorted(ref["population"].unique()):
        in_pop = ref["population"] == pop
        bands = [x for x in BANDS if (ref.loc[in_pop, "band"] == x).any()]
        for band in [*bands, "all"]:
            mask = in_pop if band == "all" else in_pop & (ref["band"] == band)
            for stat in stats:
                r = ref.loc[mask, stat].astype(float).dropna()
                o = oth[stat].astype(float).dropna() if stat in oth.columns else r.iloc[:0]
                ids = r.index[r.index.isin(o.index)]
                a = pd.DataFrame({stat: r.loc[ids]})
                c = pd.DataFrame({stat: o.loc[ids]})
                rng = np.random.default_rng(seed)
                d, plo, phi, n = S.paired_delta(a, c, np.ones(len(ids), bool), np.median, rng, stat)
                _, lo, hi, n_cl = cluster_paired_delta(
                    a[stat].to_numpy(),
                    c[stat].to_numpy(),
                    ref.loc[ids, cluster_col],
                    np.median,
                    b,
                    seed,
                )
                rows.append(
                    {
                        "population": pop,
                        "band": band,
                        "stat": stat,
                        "n": n,
                        "n_clusters": n_cl,
                        "ref_median": float(np.median(a[stat])) if len(ids) else np.nan,
                        "oth_median": float(np.median(c[stat])) if len(ids) else np.nan,
                        "delta": d,
                        "lo": lo,
                        "hi": hi,
                        "lo_pair": plo,
                        "hi_pair": phi,
                    }
                )
    return pd.DataFrame(rows)


def flag_rule(table, min_pairs: int = FLAG_MIN_PAIRS) -> list[dict]:
    """Per population and band (not "all") with >= min_pairs pairs, reading the statistics
    FLAG_READING maps the (population, band) to: the EPE statistic's paired CI above 0
    (worse) or the shrink statistic's paired CI below 0 (lower) triggers a flag."""
    flags = []
    for r in table.itertuples(index=False):
        if r.band not in BANDS or not (r.n >= min_pairs):
            continue
        epe_stat, shrink_stat = flag_reading(r.population, r.band)
        if r.stat == epe_stat and r.lo > 0:
            reason = "median EPE worse than the reference (CI above 0)"
        elif r.stat == shrink_stat and r.hi < 0:
            reason = "shrinkage ratio lower than the reference (CI below 0)"
        else:
            continue
        flags.append({"population": r.population, "band": r.band, "stat": r.stat, "n": r.n,
                      "delta": r.delta, "lo": r.lo, "hi": r.hi, "reason": reason})  # fmt: skip
    return flags


def summary_row(df, tag: str) -> dict:
    """One row per tag: per population and band (+ all) the pair count and the median over
    pairs of each reported statistic."""
    row: dict = {"tag": tag}
    for pop in sorted(df["population"].unique()):
        sub = df[df["population"] == pop]
        for band in (*BANDS, "all"):
            s = sub if band == "all" else sub[sub["band"] == band]
            row[f"{pop}_{band}_n"] = len(s)
            for stat in REPORT_STATS:
                v = s[stat].astype(float).dropna()
                row[f"{pop}_{band}_{stat}"] = float(np.median(v)) if len(v) else float("nan")
    return row


def write_summary(out_dir: Path) -> Path:
    rows = []
    for p in sorted(out_dir.glob("epe_*.csv")):
        if p.name.startswith(("epe_summary", "epe_paired", "epe_calibration")):
            continue
        df = read_scores(p)
        if len(df):
            rows.append(summary_row(df, p.stem[len("epe_") :]))
    keys = sorted({k for r in rows for k in r} - {"tag"})
    out = out_dir / "epe_summary.csv"
    with out.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=["tag", *keys])
        w.writeheader()
        for r in rows:
            w.writerow({k: _fmt(v) for k, v in r.items()})
    print(f"wrote {out} ({len(rows)} tags)")
    return out


def resolve_tag(tag_or_ckpt: str) -> str:
    """A tag, or a v2 fine-tune checkpoint path (.pt) resolved to the tag --score gives it
    (gconbench.scorer.maps.register_v2_finetune: run, step and weights hash in the name)."""
    path = Path(tag_or_ckpt)
    if path.suffix == ".pt" and path.is_file():
        from gconbench.scorer import maps as M  # noqa: N812

        return M.register_v2_finetune(path)
    return tag_or_ckpt


def expected_sizes(pairs_json: Path = PAIRS_JSON) -> dict[str, int]:
    """Pairs per population in a complete run: the Hypersim list, the HoliCity negatives and
    the ScanNet++ exam negatives."""
    import geowarp_v2_fidelity as fid

    pairs, _ = load_pair_list(pairs_json)
    rows = fid.jsonl_records(HOLICITY_MANIFEST)
    n_holi = sum(
        r["provenance"].get("control_polarity") == "negative"
        and float(r["provenance"]["flow_target"]) > 0
        for r in rows
    )
    out = {"hypersim": len(pairs), "holicity": n_holi}
    if SCANNETPP_EXAM_MANIFEST.is_file():
        out["scannetpp"] = len(ScanNetPPPopulation().rows)
    return out


def compare(
    out_dir: Path,
    ref_tag: str,
    tags: list[str],
    expected: dict[str, int] | None = None,
    allow_partial: bool = False,
) -> list[dict]:
    """Paired tables of each tag against the reference and the flag rule on each v2 tag at
    the reference's grid. A tag on another grid (r3_s2000 at 560) is context: its table is
    written, the flag rule is not applied. Refuses an incomplete reference (against
    expected) and a tag whose pair set differs, unless allow_partial."""

    def load(tag):
        p = out_dir / f"epe_{tag}.csv"
        return read_scores(p), json.loads(p.with_suffix(".meta.json").read_text("utf-8"))

    ref, ref_meta = load(ref_tag)
    check_reference_meta(ref_meta)
    if expected is not None:
        got = ref["population"].value_counts().to_dict()
        pops = ref_meta.get("populations") or list(expected)
        unsized = [x for x in pops if x not in expected]
        if unsized and not allow_partial:
            raise SystemExit(
                f"cannot check that reference {ref_tag} is complete for {unsized}: no expected "
                "size (is its manifest on this machine?)"
            )
        short = {
            k: (got.get(k, 0), n) for k, n in expected.items() if k in pops and got.get(k, 0) != n
        }
        if short and not allow_partial:
            raise SystemExit(f"reference {ref_tag} is incomplete (held, expected): {short}")
    tables, all_flags = [], []
    tags = [resolve_tag(t) for t in tags]
    for tag in tags:
        oth, meta = load(tag)
        for k in ("pair_list_sha256", "gt_version", "scannetpp_manifest_sha256", "populations"):
            if meta.get(k) != ref_meta.get(k):
                raise SystemExit(f"{tag}: {k} {meta.get(k)} != the reference's {ref_meta.get(k)}")
        if set(oth.index) != set(ref.index) and not allow_partial:
            raise SystemExit(
                f"{tag}: holds {len(oth)} pairs, the reference {len(ref)}; the pair sets differ "
                "(an unfinished or --limit run; --allow-partial to read it anyway)"
            )
        context = meta.get("res") != ref_meta.get("res") or meta.get("kind") == "v1"
        t = paired_table(ref, oth, allow_cross_grid=context)
        t.insert(0, "tag", tag)
        t.insert(1, "reading", "context, no flag rule" if context else "flag rule")
        tables.append(t)
        if context:
            print(
                f"\n=== {tag} vs {ref_tag}: context only (grid {meta.get('res')}), no flag rule ==="
            )
            continue
        flags = flag_rule(t)
        print(f"\n=== {tag} vs {ref_tag}: {len(flags)} flag(s) under the reporting rule ===")
        for f in flags:
            print(f"  FLAG {f['population']} {f['band']} {f['stat']} n={f['n']} "
                  f"delta {f['delta']:+.4f} [{f['lo']:+.4f}, {f['hi']:+.4f}]: {f['reason']}")  # fmt: skip
        all_flags += [dict(f, tag=tag) for f in flags]
    out = out_dir / f"epe_paired_{ref_tag}.csv"
    pd.concat(tables).to_csv(out, index=False, float_format="%.6f")
    print(f"wrote {out}")
    return all_flags


# ============================================================================ reading choice
# Applied only to the reference HoliCity values before scoring any candidate.
SHRINK_CANDIDATES = (
    "shrink",
    "shrink_rend",
    "shrink_ls",
    "shrink_ls_rend",
    "shrink_ls_all",
    "shrink_ls_all_rend",
)
SHRINK_TIE_ORDER = ("shrink_ls_all", "shrink_ls")  # then the candidates in the order above
EPE_CANDIDATES = ("epe_med", "epe_med_rend")


def choose_reading(ref) -> dict:
    """Per HoliCity band: each shrink candidate's per-rung value (median over the rung's
    pairs), its score (median over the band's rungs of |value - 1|) and the chosen statistic
    (smallest score; ties to shrink_ls_all, then shrink_ls, then the listed order). For the
    < 3 band also the GT whose median EPE over the band's pairs is lowest (a tie keeps the
    continuous GT, the rule of clarification 3)."""
    h = ref[ref["population"] == "holicity"].copy()
    h["flow_target"] = h["flow_target"].astype(float)
    order = [*SHRINK_TIE_ORDER, *(c for c in SHRINK_CANDIDATES if c not in SHRINK_TIE_ORDER)]
    out: dict = {}
    for band in BANDS:
        hb = h[h["band"] == band]
        if not len(hb):
            continue
        per_rung = {
            c: {
                f"{t:g}": float(np.nanmedian(g[c].astype(float))) if g[c].notna().any() else None
                for t, g in hb.groupby("flow_target")
            }
            for c in SHRINK_CANDIDATES
        }
        score = {}
        for c in SHRINK_CANDIDATES:
            dev = [abs(v - 1.0) for v in per_rung[c].values() if v is not None]
            score[c] = float(np.median(dev)) if dev else float("inf")
        chosen = min(order, key=lambda c: (score[c], order.index(c)))
        entry = {
            "pairs": len(hb),
            "rungs": sorted(per_rung["shrink"]),
            "score_median_abs_dev_from_1": score,
            "per_rung_value": per_rung,
            "shrink_statistic": chosen,
        }
        if band == "lt3":
            epe = {c: float(np.nanmedian(hb[c].astype(float))) for c in EPE_CANDIDATES}
            entry["epe_median_over_pairs"] = epe
            entry["epe_statistic"] = (
                "epe_med_rend" if epe["epe_med_rend"] < epe["epe_med"] else "epe_med"
            )
        out[band] = entry
    return out


# ============================================================================ calibration
def check_probe_csv_allowed(path: Path, decision_recorded: bool) -> None:
    parts = [x.lower() for x in Path(os.path.abspath(path)).parts]
    inside = any(parts[i : i + 2] == ["runs", "geowarp_v2"] for i in range(len(parts) - 1))
    if inside and not decision_recorded:
        raise SystemExit(
            f"{path}: round probe CSVs are read only after the round decision is recorded "
            "(pass --round-decision-recorded when authorized)"
        )


def manifest_sizes(paths) -> dict[str, tuple[int, int]]:
    sizes = {}
    for p in paths:
        with Path(p).open(encoding="utf-8") as fh:
            for line in fh:
                r = json.loads(line)
                sizes[r["pair_id"]] = (int(r["input"]["width"]), int(r["input"]["height"]))
    return sizes


def calibration_readout(df, sizes: dict) -> object:
    """Per run and band (by flow_target), for disp_med_conf and disp_med_top25: the median of
    disp * (W/2) / warp_magnitude and of disp * (H/2) / warp_magnitude, bias and MAD.

    unit_exact: every image is square, so the normalized-to-px conversion is exact. Otherwise
    the two columns bracket it (each pixel's px length lies between |d| H/2 and |d| W/2, so
    the median does too). Even when exact, the ratio compares different pixel sets: the
    probe's confident grid centres against warp_magnitude's median over all valid pixels."""

    d = df.copy()
    for c in ("flow_target", "warp_magnitude", "disp_med_conf", "disp_med_top25"):
        d[c] = pd.to_numeric(d[c], errors="coerce")
    d = d[(d["polarity"] == "negative") & (d["flow_target"] > 0) & (d["warp_magnitude"] > 0)]
    wh = []
    for pid in d["pair_id"]:
        if pid not in sizes:
            raise KeyError(f"no image size for pair {pid}")
        wh.append(sizes[pid])
    d["w"] = [x[0] for x in wh]
    d["h"] = [x[1] for x in wh]
    d["band"] = [band_of(x) for x in d["flow_target"]]
    rows = []
    for run in sorted(d["run"].unique()):
        dr = d[d["run"] == run]
        for band in [*(b for b in BANDS if (dr["band"] == b).any()), "all"]:
            s = dr if band == "all" else dr[dr["band"] == band]
            for col in ("disp_med_conf", "disp_med_top25"):
                ok = s[col].notna()
                row = {"run": run, "band": band, "col": col, "n": int(ok.sum()),
                       "unit_exact": bool((s["w"] == s["h"]).all())}  # fmt: skip
                for name, half in (("w2", s["w"] / 2.0), ("h2", s["h"] / 2.0)):
                    r = (s[col] * half / s["warp_magnitude"])[ok].to_numpy()
                    med = float(np.median(r)) if r.size else float("nan")
                    row[f"median_ratio_{name}"] = med
                    row[f"bias_{name}"] = med - 1.0
                    row[f"mad_{name}"] = float(np.median(np.abs(r - med))) if r.size else np.nan
                rows.append(row)
    return pd.DataFrame(rows)


# ============================================================================ CLI
def parse_args(argv=None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--build-pairs", action="store_true", help="draw the Hypersim list (CPU)")
    mode.add_argument("--index-band-counts", default=None, metavar="JSON",
                      help="band counts over the whole DEV index (CPU, information)")  # fmt: skip
    mode.add_argument("--add-topups", default=None, metavar="INDEX_JSON",
                      help="amend the list with low-band top-ups from an index scan (CPU)")  # fmt: skip
    mode.add_argument("--score", action="store_true")
    mode.add_argument("--summary", action="store_true")
    mode.add_argument("--compare", action="store_true")
    mode.add_argument("--from-probe-csv", nargs="+", default=None, metavar="CSV")
    mode.add_argument("--choose-reading", default=None, metavar="REF_CSV",
                      help="apply the reading criterion to the reference's CSV (CPU)")  # fmt: skip
    ap.add_argument("--model", choices=("v2raw", "v2ckpt", "r3"), default=None)
    ap.add_argument("--checkpoint", default=None)
    ap.add_argument("--device", default=None)
    ap.add_argument("--populations", default="hypersim,holicity,scannetpp")
    ap.add_argument("--limit", type=int, default=None, help="first N pairs per population")
    ap.add_argument("--max-unverified", type=int, default=0)
    ap.add_argument("--pairs", default=str(PAIRS_JSON))
    ap.add_argument("--out-dir", default=str(OUT_DIR))
    ap.add_argument("--ref-tag", default=V2_RAW_TAG)
    ap.add_argument("--tags", nargs="+", default=None, help="tags or v2 checkpoint paths (.pt)")
    ap.add_argument("--manifest", nargs="+", default=None, help="sizes for --from-probe-csv")
    ap.add_argument("--allow-partial", action="store_true", help="--compare on incomplete runs")
    ap.add_argument("--out", default=None)
    ap.add_argument("--round-decision-recorded", action="store_true",
                    help="confirm the round decision is recorded")  # fmt: skip
    return ap.parse_args(argv)


def main(argv=None) -> int:
    a = parse_args(argv)
    out_dir = Path(a.out_dir)
    if a.build_pairs:
        out = Path(a.out) if a.out else PAIRS_JSON
        if out.exists():
            raise SystemExit(f"{out} exists; the list is drawn once (move it aside to redraw)")
        build_pair_list(out)
        return 0
    if a.add_topups:
        add_topups(Path(a.pairs), Path(a.add_topups))
        return 0
    if a.index_band_counts:
        index_band_counts(Path(a.index_band_counts))
        return 0
    if a.summary:
        write_summary(out_dir)
        return 0
    if a.choose_reading:
        src = Path(a.choose_reading)
        check_reference_meta(json.loads(src.with_suffix(".meta.json").read_text("utf-8")))
        res = choose_reading(read_scores(src))
        out = Path(a.out) if a.out else src.with_name("epe_reading_choice.json")
        out.write_text(json.dumps(res, indent=1) + "\n", encoding="utf-8")
        for band, e in res.items():
            sc = ", ".join(f"{c} {v:.4f}" for c, v in e["score_median_abs_dev_from_1"].items())
            print(
                f"{band}: {e['pairs']} pairs, rungs {e['rungs']}: {sc} -> {e['shrink_statistic']}"
            )
            if "epe_statistic" in e:
                print(f"  EPE: {e['epe_median_over_pairs']} -> {e['epe_statistic']}")
        print(f"wrote {out}")
        return 0
    if a.compare:
        if not a.tags:
            raise SystemExit("--compare needs --tags")
        compare(out_dir, a.ref_tag, a.tags, expected_sizes(Path(a.pairs)), a.allow_partial)
        return 0
    if a.from_probe_csv:
        for p in a.from_probe_csv:
            check_probe_csv_allowed(Path(p), a.round_decision_recorded)
        df = pd.concat([pd.read_csv(p, dtype={"pair_id": str}) for p in a.from_probe_csv])
        mans = a.manifest or sorted(
            {str(C.RUNS_ROOT / r / "manifest.jsonl") for r in df["run"].dropna().unique()}
        )
        t = calibration_readout(df, manifest_sizes(mans))
        out = Path(a.out) if a.out else out_dir / "epe_calibration.csv"
        t.to_csv(out, index=False, float_format="%.6f")
        print(t.to_string(index=False))
        print(f"wrote {out}")
        return 0
    # --score
    if a.model is None:
        raise SystemExit("--score needs --model")
    if a.model == "v2ckpt" and not a.round_decision_recorded:
        raise SystemExit("trained checkpoints are scored only after the round decision")
    pops = []
    names = [x for x in a.populations.split(",") if x]
    pair_sha = spp_sha = None
    for n in names:
        if n == "hypersim":
            pairs, pair_sha = load_pair_list(Path(a.pairs))
            pops.append(HypersimPopulation(pairs))
        elif n == "holicity":
            pops.append(HoliCityPopulation())
        elif n == "scannetpp":
            pops.append(ScanNetPPPopulation())
            spp_sha = pops[-1].sha256
        else:
            raise SystemExit(f"unknown population {n}")
    t_load = time.time()
    model, tag, grid, meta = open_model(a.model, a.checkpoint, a.device)
    print(f"{tag}: model ready in {time.time() - t_load:.1f} s, grid {grid}", flush=True)
    meta.update(populations=names, pair_list_sha256=pair_sha, gt_version=GT_VERSION)
    if spp_sha:
        meta["scannetpp_manifest_sha256"] = spp_sha
    out_csv = out_dir / f"epe_{tag}.csv"
    try:
        check_sidecar(out_csv, meta)
        score(model, tag, grid, pops, out_csv, a.limit, a.max_unverified)
    finally:
        model.close()
    write_summary(out_dir)
    return 0


if __name__ == "__main__":
    if any(m in sys.argv for m in CPU_MODES):
        assert not torch.cuda.is_available(), "CPU mode must not see a GPU"
    raise SystemExit(main())
