"""T4 visibility AUROC: does GeoWarp's certainty separate pixels that have a counterpart from pixels that do not?

Purpose. The coverage channel (coverage_ab, the confident fraction) has so far
been calibrated only against edit presets. This instrument calibrates the
per-pixel certainty against exact ground truth: for every scored pair it knows,
for every pixel of the 560x560 coarse grid in both halves, whether that pixel
has a counterpart in the other image. It then reports the per-pixel AUROC of
cert_ab (and cert_ba) against that label, per stratum, plus the mean
certainty on each side of the label. Nothing here changes the metric.

Population. The 15 Hypersim DEV scenes (geowarp_sens_common.hypersim_dev_scenes,
volumes ai_001/006/011/016/021). The images, depths, intrinsics and poses are
produced by the training loader's own helpers (scripts/training/hypersim_pairs.py:
HypersimPairs._camera, _depth_z, _pose, _load_rgb_hdr and _tonemap_hdr), so
the per-scene real camera (K_eff, R_eff), the half-integer pixel convention and
the corrupt-keyframe filter are exactly the training labels' conventions.
Images are handed to the model as PIL RGB at native resolution (1024x768).

Arms and their exact ground truth.

  native     B = frame a+k of the same camera trajectory, k in {1, 2, 4}, up to
             10 pairs per scene (round-robin over k, seeded). Hypersim
             keyframes can be far apart (ai_001_001 cam_00 73->74 turns 176
             degrees and has no covisible pixel), so a candidate with fewer
             than 10 percent covisible A pixels (screened on a 112x112 grid) is
             skipped at plan time; the skips are printed. Every A pixel
             (sampled at the 560x560 grid centres, the RoMa coarse grid) is
             unprojected with its planar depth in the K_eff frame, moved by
             T_1to2 = pose_b @ inv(pose_a), and projected into B. Strata of the
             A->B half:
               out_of_frame  the projection lands outside B's image rectangle
                             [0, W) x [0, H) in half-integer pixel coordinates,
                             or behind B's camera (z <= 0);
               occluded      it lands inside, B has depth there, and the
                             projected depth disagrees with B's depth at the
                             landing point by 5 percent relative error or more;
               visible       inside and depth-consistent (has a counterpart);
               unknown_a     A has no geometry at that pixel (non-finite depth);
               unknown_b     it lands inside on a B pixel with no geometry.
             The two unknown strata are excluded from every AUROC. The B->A
             half is labelled the same way with the roles swapped
             (inv(T_1to2)). Pixels in the visible stratum moved by the
             projected ground-truth flow (gt_warp minus the grid), whose median
             magnitude is reported as gt_med_vis_ab.
             Depth is sampled with nearest-neighbour lookup ("nearest"), so no
             interpolated depth that exists on no surface is ever compared; the
             5 percent gate is romatch's relative_depth_error_threshold. The
             image rectangle is the exact one, which differs from romatch's
             warp_kpts bound (0, W-1): that bound drops the last native pixel
             column and row, which on the 560 grid marks the last grid column
             and row out_of_frame even at zero motion. With bounds="romatch"
             the same code reproduces romatch.utils.get_gt_warp bit-exactly,
             which is checked on every pair (romatch_mismatch_ab/_ba must be 0).
             Deviations from the spec text, both deliberate: the labels come
             from this projection at native depth and native K_eff, not from
             get_gt_warp on a resized depth with a rescaled K (resizing depth
             invents depths at edges); get_gt_warp is the per-pair parity
             reference only. And the 10 percent covisibility screen above.
             Occluded-stratum noise. The single nearest-pixel lookup also lands
             occluded labels on depth edges and grazing surfaces. On 5 real DEV
             pairs 2 to 25 percent of occluded cells had a native B pixel within
             3x3 of the landing point whose depth agrees within 5 percent, and
             0.5 to 9.5 percent projected IN FRONT of B's surface, which no true
             occlusion can do. occlusion_detail flags both per cell
             (occ_front_frac, occ_near_frac) and auroc_occ_clean repeats
             auroc_occ without them. This is a diagnostic column next to the
             rule; the rule stays on auroc_occ (romatch's own convention).

  remove     B = frame a with one instance (semantic_instance.hdf5, area 3 to 15
             percent of the frame) inpainted with cv2.inpaint (Telea, radius 5)
             on the tonemapped uint8 image. A->B: the instance pixels of A have
             no counterpart (the object is gone in B). B->A: the same pixels of
             B hold invented background that is visible nowhere in A, so they
             have no origin. Every other pixel is unchanged and maps to itself
             (zero motion).

  paste      B = frame a with an instance from ANOTHER DEV scene pasted with its
             own mask shape, its bounding box placed fully inside the frame at a
             seeded random offset. A->B: the covered A pixels have no
             counterpart. B->A: the pasted B pixels have no origin in A. Every
             other pixel is unchanged and maps to itself.

  blur_null  B = frame a with the same instance region as the paired remove pair
             Gaussian-blurred (sigma 4 native px, composited inside the mask).
             Every pixel still has its counterpart at zero motion: this is the
             appearance-only control for remove. Its truth AUROC is undefined;
             auroc_region_ab (outside vs inside the edited region) measures how
             much an appearance-only change alone depresses certainty.

             remove and blur_null share the (scene, cam, frame, instance) so they
             pair one to one. Of the five per scene, two have area in [3, 5)
             percent and three in [5, 15] percent (the pass rule uses >= 5).

Region masks are built at native resolution and taken to the grid with
geowarp_sens_common.resize_mask_to_grid (nearest); auroc_region_band2_ab
repeats the region AUROC with the pixels within 2 grid px of the region
boundary excluded, to show how much the resize boundary matters.

Outputs (resumable, skip-done on pair_id):
  {out_dir}/visibility_{tag}.csv            one row per pair
  {out_dir}/visibility_maps_{tag}/{pid}.npz native arm only: the four model maps
                                            plus strata_ab/strata_ba (codes below)
                                            and gt_warp_ab/gt_warp_ba (normalized)
  {out_dir}/visibility_summary.json         from --summary

Pre-registered pass rules (--summary, read both tags):
  native: r3 median per-pair auroc_oof_ab >= 0.90 and auroc_occ_ab >= 0.75, and
          for each of the two "r3 not more than 0.02 below base" is read as
          the median over pairs of the paired difference r3 - base (joined on
          pair_id) >= -0.02. The unpaired reading median(r3) - median(base) is
          reported next to it under info_unpaired, not ruled on;
  remove, area_frac_gt >= 0.05: r3 median auroc_ab >= 0.80 and the median of
          the paired difference auroc_ab(remove) - auroc_region_ab(blur_null)
          >= 0.15. Both are ruled on r3 only; the base values are in info_base.
          AUROC(blur_null) is its auroc_region_ab (outside vs inside the edited
          region), since its truth AUROC is undefined by construction.
The summary JSON writes NaN as null (strict JSON).

Guards: only DEV-volume scenes are accepted (--scenes is checked); a TF32
process is refused before and after the model load; a resumed CSV with a cut
last line is repaired and one with a different header is refused.

Usage (main venv; the GPU run is launched by the orchestrator):
  python -I scripts/geowarp_sens_visibility.py --tag r3
  python -I scripts/geowarp_sens_visibility.py --tag base
  python -I scripts/geowarp_sens_visibility.py --summary
  python -I scripts/geowarp_sens_visibility.py --tag base --device cpu --limit 1 --arms native --out-dir runs/geowarp/sens/_smoke
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import sys
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F  # noqa: N812
from PIL import Image

_SCRIPTS = Path(__file__).resolve().parent
sys.path.insert(0, str(_SCRIPTS))
sys.path.insert(0, str(_SCRIPTS / "training"))

import geowarp_sens_common as C  # noqa: E402, N812

ARMS = ("native", "remove", "paste", "blur_null")
NATIVE_STRIDES = (1, 2, 4)
N_NATIVE = 10
MIN_VIS_FRAC = 0.10  # native candidates with fewer covisible A pixels are skipped at plan time
SCREEN_GRID = (112, 112)  # grid for that screening (the labels themselves use 560)
N_SYNTH = 5  # per scene for remove (= blur_null) and for paste
N_SMALL = 2  # of the five, how many come from the small area bucket
AREA_BAND = (0.03, 0.15)
AREA_SPLIT = 0.05  # small bucket [0.03, 0.05), large bucket [0.05, 0.15]
POOL_PER_BUCKET = 8  # instance candidates kept per scene and bucket
BLUR_SIGMA = 4.0
INPAINT_RADIUS = 5
REL_DEPTH_THRESH = 0.05
DEPTH_INTERP = "nearest"
MIN_CLASS = 100  # fewer grid pixels than this in either class -> AUROC is NaN
BAND_PX = 2
NEAR_RADIUS = 1  # 3x3 neighbourhood for the occlusion near-miss diagnostic

# strata codes stored in the npz
UNKNOWN_A, VISIBLE, OUT_OF_FRAME, OCCLUDED, UNKNOWN_B = 0, 1, 2, 3, 4


# ----------------------------------------------------------------------------- ground truth


def _grid_points(gh: int, gw: int, dtype=torch.float64) -> torch.Tensor:
    """(gh*gw, 2) normalized (x, y) cell centres, the get_gt_warp / RoMa coarse grid."""
    ys = torch.linspace(-1 + 1 / gh, 1 - 1 / gh, gh, dtype=dtype)
    xs = torch.linspace(-1 + 1 / gw, 1 - 1 / gw, gw, dtype=dtype)
    yy, xx = torch.meshgrid(ys, xs, indexing="ij")
    return torch.stack((xx, yy), dim=-1).reshape(-1, 2)


def _sample(
    depth: torch.Tensor, pts: torch.Tensor, mode: str, padding: str = "zeros"
) -> torch.Tensor:
    return F.grid_sample(
        depth[None, None], pts[None, :, None], mode=mode, padding_mode=padding, align_corners=False
    )[0, 0, :, 0]


def _project(depth_a, depth_b, t_1to2, k_a, k_b, grid, mode, bounds):
    """The projection core shared by covis_strata and occlusion_detail.

    The arithmetic mirrors romatch.utils.warp_kpts line by line (pixel coords
    w*(x+1)/2, unproject with inv(K_a), rigid move, project with K_b, B's depth
    sampled at the landing point). Returns float64 torch tensors over the
    flattened grid: z0 (A depth), u, v (landing point in B native px), z2
    (projected depth), z1 (B depth there), inside (bool), xn (normalized B coords),
    and d1 (B's native depth map).
    """
    gh, gw = grid
    d0 = torch.as_tensor(np.asarray(depth_a), dtype=torch.float64)
    d1 = torch.as_tensor(np.asarray(depth_b), dtype=torch.float64)
    t = torch.as_tensor(np.asarray(t_1to2), dtype=torch.float64)
    ka = torch.as_tensor(np.asarray(k_a), dtype=torch.float64)
    kb = torch.as_tensor(np.asarray(k_b), dtype=torch.float64)
    h0, w0 = d0.shape
    h1, w1 = d1.shape

    # float32 linspace cast to double, exactly as get_gt_warp builds its query grid
    pts = _grid_points(gh, gw, torch.float32).double()
    z0 = _sample(d0, pts, mode)
    px = torch.stack((w0 * (pts[:, 0] + 1) / 2, h0 * (pts[:, 1] + 1) / 2), dim=-1)
    ph = torch.cat([px, torch.ones_like(px[:, :1])], dim=-1) * z0[:, None]
    cam = torch.linalg.inv(ka) @ ph.T
    cam2 = t[:3, :3] @ cam + t[:3, [3]]
    z2 = cam2[2]
    proj = (kb @ cam2).T
    if bounds == "romatch":
        uv = proj[:, :2] / (proj[:, [2]] + 1e-4)  # romatch's guard, kept for parity
    else:
        # exact perspective division; romatch's +1e-4 shrinks every flow by 1e-4/z
        # (0.05 native px at the image edge for z = 1 m). z <= 0 is out of frame below.
        uv = proj[:, :2] / torch.where(
            proj[:, [2]].abs() > 1e-12, proj[:, [2]], torch.full_like(proj[:, [2]], 1e-12)
        )
    u, v = uv[:, 0], uv[:, 1]
    if bounds == "romatch":
        inside = (u > 0) & (u < w1 - 1) & (v > 0) & (v < h1 - 1)
    elif bounds == "exact":
        inside = (u >= 0) & (u < w1) & (v >= 0) & (v < h1) & (z2 > 0)
    else:
        raise ValueError(f"unknown bounds {bounds!r}")
    xn = torch.stack((2 * u / w1 - 1, 2 * v / h1 - 1), dim=-1)
    # romatch samples with zero padding; the exact rectangle clamps at the border so a
    # landing point in the outermost half pixel reads the edge pixel instead of a zero
    z1 = _sample(d1, xn, mode, "zeros" if bounds == "romatch" else "border")
    return {"z0": z0, "u": u, "v": v, "z2": z2, "z1": z1, "inside": inside, "xn": xn, "d1": d1}


def covis_strata(
    depth_a: np.ndarray,
    depth_b: np.ndarray,
    t_1to2: np.ndarray,
    k_a: np.ndarray,
    k_b: np.ndarray,
    grid: tuple[int, int] = (C.GRID, C.GRID),
    mode: str = DEPTH_INTERP,
    thresh: float = REL_DEPTH_THRESH,
    bounds: str = "exact",
) -> tuple[np.ndarray, np.ndarray]:
    """Per-grid-pixel covisibility strata of the A->B half, and the projected positions.

    The arithmetic mirrors romatch.utils.warp_kpts line by line (pixel coords
    w*(x+1)/2, unproject with inv(K_a), rigid move, project with K_b,
    relative depth error against B's depth at the landing point).
    bounds="exact" uses the image rectangle [0, W) x [0, H), an exact perspective
    division, and treats z <= 0 as out of frame; bounds="romatch" uses warp_kpts'
    open interval (0, W-1), its +1e-4 in the division and no z check, and then
    (strata == VISIBLE) equals get_gt_warp's prob exactly.

    Depths are planar z in the frames K_a / K_b project from, at their native
    resolution (no resize, so K needs no rescale); 0 marks no geometry.
    Returns strata (gh, gw) uint8 and gt_warp (gh, gw, 2) in normalized B coords.
    """
    gh, gw = grid
    p = _project(depth_a, depth_b, t_1to2, k_a, k_b, grid, mode, bounds)
    z0, z1, z2, inside = p["z0"], p["z1"], p["z2"], p["inside"]
    rel = ((z1 - z2) / z1).abs()
    consistent = rel < thresh  # NaN and inf compare False, as in romatch

    s = torch.full((gh * gw,), VISIBLE, dtype=torch.uint8)
    s[~consistent] = OCCLUDED
    s[(z1 == 0) & inside] = UNKNOWN_B
    s[~inside] = OUT_OF_FRAME
    s[z0 == 0] = UNKNOWN_A
    if bounds == "romatch":
        # romatch has no unknown_b: a zero depth at the landing point is just invalid
        s[s == UNKNOWN_B] = OCCLUDED
    return s.reshape(gh, gw).numpy(), p["xn"].reshape(gh, gw, 2).float().numpy()


def occlusion_detail(
    depth_a: np.ndarray,
    depth_b: np.ndarray,
    t_1to2: np.ndarray,
    k_a: np.ndarray,
    k_b: np.ndarray,
    strata: np.ndarray,
    grid: tuple[int, int] = (C.GRID, C.GRID),
    thresh: float = REL_DEPTH_THRESH,
    radius: int = NEAR_RADIUS,
) -> tuple[np.ndarray, np.ndarray]:
    """Two diagnostic flags on the OCCLUDED stratum of covis_strata (exact bounds).

    front: the projected depth is smaller than B's depth at the landing point,
        so the A point would sit in front of the surface B sees. No true
        occlusion can do that; these cells come from depth edges and grazing
        angles where the single nearest-pixel lookup reads a different surface.
    near: some native B pixel in the (2*radius+1)^2 neighbourhood of the
        nearest landing pixel has a depth that agrees with the projected depth
        within thresh, so the label hinges on the nearest-pixel rounding.
    The clean occluded set is OCCLUDED and neither flag. The flags never change
    the strata or any pre-registered rule; they feed auroc_occ_clean only.
    Returns (front, near), boolean (gh, gw), both False outside OCCLUDED.
    """
    gh, gw = grid
    p = _project(depth_a, depth_b, t_1to2, k_a, k_b, grid, DEPTH_INTERP, "exact")
    occ = torch.as_tensor(np.asarray(strata).reshape(-1) == OCCLUDED)
    z2, z1, d1 = p["z2"], p["z1"], p["d1"]
    h1, w1 = d1.shape
    front = occ & (z2 < z1)
    # nearest native pixel, the index grid_sample(nearest, align_corners=False) reads
    ci = torch.round(p["u"] - 0.5).clamp(0, w1 - 1).long()
    ri = torch.round(p["v"] - 0.5).clamp(0, h1 - 1).long()
    near = torch.zeros_like(occ)
    idx = occ.nonzero().squeeze(1)
    if idx.numel():
        zz = z2[idx]
        for dy in range(-radius, radius + 1):
            for dx in range(-radius, radius + 1):
                r = (ri[idx] + dy).clamp(0, h1 - 1)
                c = (ci[idx] + dx).clamp(0, w1 - 1)
                d = d1[r, c]
                ok = (d > 0) & torch.isfinite(d) & (((d - zz) / d).abs() < thresh)
                near[idx] |= ok
    return front.reshape(gh, gw).numpy(), near.reshape(gh, gw).numpy()


def romatch_valid(
    depth_a, depth_b, t_1to2, k_a, k_b, grid=(C.GRID, C.GRID), mode=DEPTH_INTERP
) -> np.ndarray:
    """romatch.utils.get_gt_warp's covisibility mask on the grid (the parity reference)."""
    from romatch.utils.utils import get_gt_warp

    gh, gw = grid
    _, prob = get_gt_warp(
        torch.as_tensor(np.asarray(depth_a), dtype=torch.float32)[None],
        torch.as_tensor(np.asarray(depth_b), dtype=torch.float32)[None],
        torch.as_tensor(np.asarray(t_1to2), dtype=torch.float32)[None],
        torch.as_tensor(np.asarray(k_a), dtype=torch.float32)[None],
        torch.as_tensor(np.asarray(k_b), dtype=torch.float32)[None],
        depth_interpolation_mode=mode,
        relative_depth_error_threshold=REL_DEPTH_THRESH,
        H=gh,
        W=gw,
    )
    return prob[0].numpy() > 0.5


def romatch_parity_mismatch(depth_a, depth_b, t_1to2, k_a, k_b, grid=(C.GRID, C.GRID)) -> int:
    """Grid pixels where covis_strata(bounds='romatch') disagrees with get_gt_warp. Must be 0.

    Both sides get the same float32-rounded inputs (get_gt_warp is handed float32
    tensors and casts them to double), so any nonzero count is a logic difference.
    """
    depth_a, depth_b, t_1to2, k_a, k_b = (
        np.asarray(x, dtype=np.float32) for x in (depth_a, depth_b, t_1to2, k_a, k_b)
    )
    s, _ = covis_strata(depth_a, depth_b, t_1to2, k_a, k_b, grid=grid, bounds="romatch")
    return int(
        ((s == VISIBLE) != romatch_valid(depth_a, depth_b, t_1to2, k_a, k_b, grid=grid)).sum()
    )


# ----------------------------------------------------------------------------- AUROC


def auroc(
    scores: np.ndarray,
    positive: np.ndarray,
    keep: np.ndarray | None = None,
    min_class: int = MIN_CLASS,
) -> float:
    """Exact AUROC of scores against the boolean label, NaN if a class is too small.

    positive = "has a counterpart"; a certainty that separates perfectly gives 1.
    keep restricts the pixels that enter (strata excluded from the comparison).
    Computed as the Mann-Whitney U statistic over average ranks, which equals
    sklearn's roc_auc_score including ties (pinned by the unit test) and takes
    about 0.05 s on the full 560x560 grid instead of 0.5 s, so no subsampling.
    """
    from scipy.stats import rankdata

    s = np.asarray(scores, dtype=np.float64).ravel()
    y = np.asarray(positive, dtype=bool).ravel()
    if keep is not None:
        k = np.asarray(keep, dtype=bool).ravel()
        s, y = s[k], y[k]
    n_pos = int(y.sum())
    if n_pos < min_class or (y.size - n_pos) < min_class:
        return float("nan")
    n_neg = y.size - n_pos
    r = rankdata(s)  # average ranks for ties
    u = r[y].sum() - n_pos * (n_pos + 1) / 2.0
    return float(u / (n_pos * n_neg))


def _mean(x: np.ndarray, m: np.ndarray) -> float:
    return float(x[m].mean()) if m.any() else float("nan")


def boundary_band(mask: np.ndarray, r: int = BAND_PX) -> np.ndarray:
    """Pixels within r grid px of the mask boundary (dilation minus erosion)."""
    from scipy import ndimage

    st = np.ones((3, 3), dtype=bool)
    dil = ndimage.binary_dilation(mask, structure=st, iterations=r)
    ero = ndimage.binary_erosion(mask, structure=st, iterations=r, border_value=0)
    return dil & ~ero


# ----------------------------------------------------------------------------- arm images


def instance_candidates(
    inst: np.ndarray, band: tuple[float, float] = AREA_BAND
) -> list[tuple[int, float]]:
    """(instance id, area fraction of the frame) for every instance id >= 0 inside the band."""
    ids, counts = np.unique(inst[inst >= 0], return_counts=True)
    fr = counts / inst.size
    return [(int(i), float(f)) for i, f in zip(ids, fr, strict=True) if band[0] <= f <= band[1]]


def bucket_of(area: float) -> str:
    return "small" if area < AREA_SPLIT else "large"


def make_remove(img: np.ndarray, mask: np.ndarray, radius: int = INPAINT_RADIUS) -> np.ndarray:
    """Telea inpainting of the mask on a uint8 RGB image; pixels outside the mask are untouched."""
    import cv2

    out = cv2.inpaint(
        np.ascontiguousarray(img), mask.astype(np.uint8) * 255, radius, cv2.INPAINT_TELEA
    )
    out[~mask] = img[~mask]  # guarantee identity outside (Telea already leaves them, this pins it)
    return out


def make_blur(img: np.ndarray, mask: np.ndarray, sigma: float = BLUR_SIGMA) -> np.ndarray:
    """Gaussian blur (sigma in native px) composited inside the mask only."""
    import cv2

    blurred = cv2.GaussianBlur(
        img, (0, 0), sigmaX=sigma, sigmaY=sigma, borderType=cv2.BORDER_REFLECT_101
    )
    out = img.copy()
    out[mask] = blurred[mask]
    return out


def paste_offset(
    rng: random.Random, donor_mask: np.ndarray, w: int, h: int
) -> tuple[int, int, tuple[int, int, int, int]]:
    """Seeded target top-left (x0, y0) for the donor mask's bounding box, fully inside a (h, w) frame.

    Returns (x0, y0, bbox) with bbox = (y_min, y_max_excl, x_min, x_max_excl) in donor coordinates.
    """
    ys, xs = np.nonzero(donor_mask)
    y0b, y1b, x0b, x1b = int(ys.min()), int(ys.max()) + 1, int(xs.min()), int(xs.max()) + 1
    bw, bh = x1b - x0b, y1b - y0b
    if bw > w or bh > h:
        raise ValueError("donor instance bounding box is larger than the target frame")
    return rng.randint(0, w - bw), rng.randint(0, h - bh), (y0b, y1b, x0b, x1b)


def make_paste(
    img: np.ndarray,
    donor_img: np.ndarray,
    donor_mask: np.ndarray,
    x0: int,
    y0: int,
    bbox: tuple[int, int, int, int],
) -> tuple[np.ndarray, np.ndarray]:
    """Paste the donor instance (mask-shaped) with its bbox at (x0, y0). Returns (B image, pasted mask in B)."""
    h, w = img.shape[:2]
    y0b, y1b, x0b, x1b = bbox
    m = donor_mask[y0b:y1b, x0b:x1b]
    patch = donor_img[y0b:y1b, x0b:x1b]
    bh, bw = m.shape
    if x0 < 0 or y0 < 0 or x0 + bw > w or y0 + bh > h:
        raise ValueError("paste would leave the frame")
    out = img.copy()
    pasted = np.zeros((h, w), dtype=bool)
    pasted[y0 : y0 + bh, x0 : x0 + bw] = m
    region = out[y0 : y0 + bh, x0 : x0 + bw]
    region[m] = patch[m]
    return out, pasted


# ----------------------------------------------------------------------------- per-pair statistics


def native_vis_stats(
    maps: dict[str, np.ndarray],
    strata: dict[str, np.ndarray],
    occ_detail: dict[str, tuple[np.ndarray, np.ndarray]] | None = None,
) -> dict[str, float]:
    """Truth-labelled AUROCs and certainty means for the native arm, both halves.

    occ_detail[half] = (front, near) from occlusion_detail. With it, the
    fractions of the occluded stratum that are in front of B's surface or a
    3x3 near miss are reported, and auroc_occ_clean_{half} repeats auroc_occ
    with those cells left out (a diagnostic; the pass rule stays on auroc_occ).
    """
    out: dict[str, float] = {}
    for half in ("ab", "ba"):
        s = strata[half]
        cert = maps[f"cert_{half}"]
        conf = cert > C.CERT_THRESH
        vis, oof, occ = s == VISIBLE, s == OUT_OF_FRAME, s == OCCLUDED
        nocp = oof | occ
        out[f"frac_vis_{half}"] = float(vis.mean())
        out[f"frac_oof_{half}"] = float(oof.mean())
        out[f"frac_occ_{half}"] = float(occ.mean())
        out[f"frac_unk_{half}"] = float(((s == UNKNOWN_A) | (s == UNKNOWN_B)).mean())
        out[f"auroc_{half}"] = auroc(cert, vis, vis | nocp)
        out[f"auroc_oof_{half}"] = auroc(cert, vis, vis | oof)
        out[f"auroc_occ_{half}"] = auroc(cert, vis, vis | occ)
        out[f"cert_cp_{half}"] = _mean(cert, vis)
        out[f"cert_nocp_{half}"] = _mean(cert, nocp)
        out[f"cert_oof_{half}"] = _mean(cert, oof)
        out[f"cert_occ_{half}"] = _mean(cert, occ)
        out[f"conf_frac_cp_{half}"] = _mean(conf, vis)
        out[f"conf_frac_nocp_{half}"] = _mean(conf, nocp)
        if occ_detail is not None:
            front, near = occ_detail[half]
            clean = occ & ~front & ~near
            n_occ = int(occ.sum())
            out[f"occ_front_frac_{half}"] = (
                float((front & occ).sum() / n_occ) if n_occ else float("nan")
            )
            out[f"occ_near_frac_{half}"] = (
                float((near & occ).sum() / n_occ) if n_occ else float("nan")
            )
            out[f"auroc_occ_clean_{half}"] = auroc(cert, vis, vis | clean)
            out[f"cert_occ_clean_{half}"] = _mean(cert, clean)
    return out


def flow_error_stats(
    maps: dict[str, np.ndarray], strata_ab: np.ndarray, gt_warp_ab: np.ndarray
) -> dict[str, float]:
    """True motion and endpoint error on the visible stratum of A->B (normalized units)."""
    gt_disp = (
        gt_warp_ab.astype(np.float64)
        - _grid_points(*strata_ab.shape).reshape(*strata_ab.shape, 2).numpy()
    )
    gt_mag = np.linalg.norm(gt_disp, axis=-1)
    epe = np.linalg.norm(maps["disp_ab"].astype(np.float64) - gt_disp, axis=-1)
    vis = strata_ab == VISIBLE
    vc = vis & (maps["cert_ab"] > C.CERT_THRESH)
    return {
        "gt_med_vis_ab": float(np.median(gt_mag[vis])) if vis.any() else float("nan"),
        "epe_med_vis_conf_ab": float(np.median(epe[vc])) if vc.any() else float("nan"),
        "epe_med_vis_ab": float(np.median(epe[vis])) if vis.any() else float("nan"),
    }


def region_vis_stats(maps: dict[str, np.ndarray], region: np.ndarray, arm: str) -> dict[str, float]:
    """Synthetic arms: region is the edited region on the grid, the same pixels in both halves.

    For remove and paste the region is exactly the no-counterpart set, so
    auroc_{half} = auroc_region_{half}; for blur_null every pixel has a
    counterpart, auroc_{half} is NaN, and auroc_region_{half} is the
    appearance-only confound.
    """
    out: dict[str, float] = {}
    band = boundary_band(region)
    truth_known = arm in ("remove", "paste")
    for half in ("ab", "ba"):
        cert = maps[f"cert_{half}"]
        conf = cert > C.CERT_THRESH
        outside = ~region
        out[f"auroc_region_{half}"] = auroc(cert, outside)
        out[f"auroc_region_band2_{half}"] = auroc(cert, outside, ~band)
        out[f"auroc_{half}"] = out[f"auroc_region_{half}"] if truth_known else float("nan")
        cp = outside if truth_known else np.ones_like(region)
        nocp = region if truth_known else np.zeros_like(region)
        out[f"cert_cp_{half}"] = _mean(cert, cp)
        out[f"cert_nocp_{half}"] = _mean(cert, nocp)
        out[f"conf_frac_cp_{half}"] = _mean(conf, cp)
        out[f"conf_frac_nocp_{half}"] = _mean(conf, nocp)
    return out


def _keys(fn, *args) -> list[str]:
    return list(fn(*args).keys())


def _dummy_maps() -> dict[str, np.ndarray]:
    g = 16
    return {
        "disp_ab": np.zeros((g, g, 2), np.float32),
        "cert_ab": np.ones((g, g), np.float32),
        "disp_ba": np.zeros((g, g, 2), np.float32),
        "cert_ba": np.ones((g, g), np.float32),
    }


SCALAR_KEYS = list(C.scalar_stats(torch.zeros(1, 4, 8, 4), torch.ones(1, 4, 8)).keys())
SPATIAL_KEYS = _keys(C.spatial_stats, _dummy_maps())
MASK_KEYS = _keys(C.mask_stats, _dummy_maps(), np.eye(16, dtype=bool), np.eye(16, dtype=bool))
VIS_KEYS: list[str] = []
for _h in ("ab", "ba"):
    VIS_KEYS += [
        f"{p}_{_h}"
        for p in (
            "auroc",
            "auroc_oof",
            "auroc_occ",
            "auroc_occ_clean",
            "auroc_region",
            "auroc_region_band2",
            "frac_vis",
            "frac_oof",
            "frac_occ",
            "frac_unk",
            "occ_front_frac",
            "occ_near_frac",
            "cert_cp",
            "cert_nocp",
            "cert_oof",
            "cert_occ",
            "cert_occ_clean",
            "conf_frac_cp",
            "conf_frac_nocp",
            "romatch_mismatch",
        )
    ]
FLOW_KEYS = ["gt_med_vis_ab", "epe_med_vis_conf_ab", "epe_med_vis_ab"]
PARAM_KEYS = [
    "pair_id",
    "arm",
    "tag",
    "scene",
    "cam",
    "frame_a",
    "frame_b",
    "stride",
    "instance_id",
    "area_frac_gt",
    "area_bucket",
    "donor_scene",
    "donor_cam",
    "donor_frame",
    "paste_x",
    "paste_y",
    "shift_refpx",
]
FIELDS = PARAM_KEYS + VIS_KEYS + FLOW_KEYS + SCALAR_KEYS + SPATIAL_KEYS + MASK_KEYS + ["secs"]


# ----------------------------------------------------------------------------- plan


@dataclass
class Task:
    arm: str
    scene: str
    cam: str
    frame_a: int
    frame_b: int | None = None
    instance_id: int | None = None
    area: float | None = None
    donor: tuple[str, str, int, int, float] | None = None  # (scene, cam, frame, instance, area)
    paste_xy: tuple[int, int] | None = None
    extra: dict = field(default_factory=dict)

    @property
    def pair_id(self) -> str:
        base = f"vis_{self.arm}_{self.scene}_{self.cam}_{self.frame_a:04d}"
        if self.arm == "native":
            return f"{base}_{self.frame_b:04d}"
        if self.arm in ("remove", "blur_null"):
            return f"{base}_i{self.instance_id}"
        ds, dc, df, di, _ = self.donor
        return f"{base}_from_{ds}_{dc}_{df:04d}_i{di}_x{self.paste_xy[0]}_y{self.paste_xy[1]}"


class SceneIO:
    """One scene through the training loader's helpers (exact training conventions)."""

    def __init__(self, scene: str) -> None:
        import hypersim_pairs as hp

        self.hp = hp
        self.scene = scene
        self.root = C.DATA_ROOT / "hypersim"
        self.ds = hp.HypersimPairs(
            self.root,
            [scene],
            ht=C.GRID,
            wt=C.GRID,
            strides=NATIVE_STRIDES,
            cells={"native": 1.0},
            paste_p=0.0,
        )
        self.sdir = self.root / scene
        self.mpu = hp._meters_per_asset_unit(self.sdir)

    def frames(self) -> list[tuple[str, int]]:
        """(cam, frame) of every frame that appears in a valid pair (corrupt keyframes excluded)."""
        s = {(c, a) for _, c, a, _ in self.ds.index} | {(c, b) for _, c, _, b in self.ds.index}
        return sorted(s)

    def image(self, cam: str, idx: int) -> np.ndarray:
        _, final, _ = self.ds._paths(self.scene, cam, idx)
        return self.hp._tonemap_hdr(self.ds._load_rgb_hdr(final, idx))

    def instances(self, cam: str, idx: int) -> np.ndarray:
        _, _, geom = self.ds._paths(self.scene, cam, idx)
        return self.hp._h5(geom / f"frame.{idx:04d}.semantic_instance.hdf5")

    def geometry(self, cam: str, a: int, b: int):
        """(depth_a, depth_b, K_eff, T_1to2) exactly as HypersimPairs.__getitem__ builds the native cell."""
        _, _, geom = self.ds._paths(self.scene, cam, a)
        h, w = self.hp._h5(geom / f"frame.{a:04d}.depth_meters.hdf5").shape
        k_eff, r_eff = self.ds._camera(self.scene, w, h)
        da = self.ds._depth_z(geom, a, k_eff)
        db = self.ds._depth_z(geom, b, k_eff)
        rt_a = self.ds._pose(self.sdir, cam, a, self.mpu, r_eff)
        rt_b = self.ds._pose(self.sdir, cam, b, self.mpu, r_eff)
        return da, db, k_eff, rt_b @ np.linalg.inv(rt_a)


def _instance_pool(io: SceneIO, rng: random.Random) -> dict[str, list[tuple[str, int, int, float]]]:
    """Per bucket, up to POOL_PER_BUCKET (cam, frame, instance, area) candidates on distinct frames."""
    frames = io.frames()
    rng.shuffle(frames)
    pool: dict[str, list] = {"small": [], "large": []}
    for cam, f in frames:
        if all(len(v) >= POOL_PER_BUCKET for v in pool.values()):
            break
        cands = instance_candidates(io.instances(cam, f))
        rng.shuffle(cands)
        for bucket in sorted(pool, key=lambda b: len(pool[b])):
            if len(pool[bucket]) >= POOL_PER_BUCKET:
                continue
            hit = [c for c in cands if bucket_of(c[1]) == bucket]
            if hit:
                pool[bucket].append((cam, f, hit[0][0], hit[0][1]))
                break  # one candidate per frame keeps the frames distinct
    return pool


def donor_at(
    dio: SceneIO, cam: str, frame: int, inst: int, shape: tuple[int, int], with_image: bool = True
) -> tuple[np.ndarray | None, np.ndarray]:
    """Donor (image, instance mask) resized to the target frame shape when the sizes differ."""
    dmask = dio.instances(cam, frame) == inst
    dimg = dio.image(cam, frame) if with_image else None
    h, w = shape
    if dmask.shape != (h, w):
        dmask = (
            np.array(Image.fromarray(dmask.astype(np.uint8) * 255).resize((w, h), Image.NEAREST))
            > 127
        )
        if dimg is not None:
            dimg = np.array(Image.fromarray(dimg).resize((w, h), Image.BILINEAR))
    return dimg, dmask


def load_or_build_plan(scenes: list[str], seed: int, out_dir: Path) -> list[Task]:
    """The plan, cached as JSON next to the CSVs so both tags score exactly the same pairs."""
    import hashlib

    key = hashlib.sha1(",".join(scenes).encode()).hexdigest()[:8]
    path = out_dir / f"visibility_plan_seed{seed}_{key}.json"
    if path.is_file():
        raw = json.loads(path.read_text(encoding="utf-8"))
        return [
            Task(
                **{
                    **r,
                    "donor": tuple(r["donor"]) if r["donor"] else None,
                    "paste_xy": tuple(r["paste_xy"]) if r["paste_xy"] else None,
                }
            )
            for r in raw
        ]
    plan = build_plan(scenes, seed)
    out_dir.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps([asdict(t) for t in plan], indent=1), encoding="utf-8")
    print(f"plan cached at {path}", flush=True)
    return plan


def build_plan(scenes: list[str], seed: int) -> list[Task]:
    """Deterministic task list given the seed. Independent of the checkpoint tag."""
    ios = {s: SceneIO(s) for s in scenes}
    pools = {s: _instance_pool(ios[s], random.Random(f"{seed}:{s}:pool")) for s in scenes}
    plan: list[Task] = []
    for s in scenes:
        io = ios[s]
        # native: round-robin over the strides
        rng = random.Random(f"{seed}:{s}:native")
        by_k: dict[int, list] = {k: [] for k in NATIVE_STRIDES}
        for _, cam, a, b in io.ds.index:
            by_k[b - a].append((cam, a, b))
        for k in NATIVE_STRIDES:
            rng.shuffle(by_k[k])
        picked: list = []
        rejected = 0
        while len(picked) < N_NATIVE and any(by_k.values()):
            for k in NATIVE_STRIDES:
                while by_k[k] and len(picked) < N_NATIVE:
                    cam, a, b = by_k[k].pop()
                    da, db, kk, t = io.geometry(cam, a, b)
                    st, _ = covis_strata(da, db, t, kk, kk, grid=SCREEN_GRID)
                    if (st == VISIBLE).mean() >= MIN_VIS_FRAC:
                        picked.append((cam, a, b))
                        break
                    rejected += 1
        if rejected:
            print(
                f"{s}: {rejected} native candidates below {MIN_VIS_FRAC:.0%} covisible skipped",
                flush=True,
            )
        plan += [Task("native", s, cam, a, frame_b=b) for cam, a, b in picked]

        # remove and blur_null: the same (frame, instance), 2 small + 3 large
        sel = pools[s]["small"][:N_SMALL] + pools[s]["large"][: N_SYNTH - N_SMALL]
        if len(sel) < N_SYNTH:
            print(f"warning: {s}: only {len(sel)} remove candidates in the area band", flush=True)
        for arm in ("remove", "blur_null"):
            plan += [Task(arm, s, cam, f, instance_id=i, area=ar) for cam, f, i, ar in sel]

        # paste: target frames not used above, donors from another DEV scene
        rng = random.Random(f"{seed}:{s}:paste")
        used = {(c, f) for c, f, _, _ in sel}
        targets = [fr for fr in io.frames() if fr not in used]
        rng.shuffle(targets)
        others = [o for o in scenes if o != s]
        for j in range(min(N_SYNTH, len(targets))):
            bucket = "small" if j < N_SMALL else "large"
            donors = [o for o in others if pools[o][bucket]]
            if not donors:
                continue
            ds_ = rng.choice(donors)
            dcam, df, di, dar = rng.choice(pools[ds_][bucket])
            cam, f = targets[j]
            h, w = io.instances(cam, f).shape
            _, dmask = donor_at(ios[ds_], dcam, df, di, (h, w), with_image=False)
            x0, y0, _ = paste_offset(rng, dmask, w, h)
            plan.append(
                Task(
                    "paste",
                    s,
                    cam,
                    f,
                    instance_id=di,
                    area=dar,
                    donor=(ds_, dcam, df, di, dar),
                    paste_xy=(x0, y0),
                )
            )
    return plan


# ----------------------------------------------------------------------------- scoring


def _save_native(path: Path, maps: dict, strata: dict, gt: dict, occ_detail: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(  # uncompressed: float maps barely compress and zlib costs about 2 s per pair
        path,
        **{k: v.astype(np.float32) for k, v in maps.items()},
        strata_ab=strata["ab"].astype(np.uint8),
        strata_ba=strata["ba"].astype(np.uint8),
        gt_warp_ab=gt["ab"].astype(np.float32),
        gt_warp_ba=gt["ba"].astype(np.float32),
        occ_front_ab=occ_detail["ab"][0],
        occ_near_ab=occ_detail["ab"][1],
        occ_front_ba=occ_detail["ba"][0],
        occ_near_ba=occ_detail["ba"][1],
    )


def build_pair(task: Task, ios: dict[str, SceneIO]):
    """(im_a, im_b, truth) for one task. truth holds strata/gt (native) or the region mask (native res)."""
    io = ios[task.scene]
    img_a = io.image(task.cam, task.frame_a)
    if task.arm == "native":
        da, db, k, t = io.geometry(task.cam, task.frame_a, task.frame_b)
        img_b = io.image(task.cam, task.frame_b)
        s_ab, g_ab = covis_strata(da, db, t, k, k)
        s_ba, g_ba = covis_strata(db, da, np.linalg.inv(t), k, k)
        truth = {
            "strata": {"ab": s_ab, "ba": s_ba},
            "occ_detail": {
                "ab": occlusion_detail(da, db, t, k, k, s_ab),
                "ba": occlusion_detail(db, da, np.linalg.inv(t), k, k, s_ba),
            },
            "gt": {"ab": g_ab, "ba": g_ba},
            "romatch_mismatch_ab": romatch_parity_mismatch(da, db, t, k, k),
            "romatch_mismatch_ba": romatch_parity_mismatch(db, da, np.linalg.inv(t), k, k),
        }
        return img_a, img_b, truth
    if task.arm in ("remove", "blur_null"):
        mask = io.instances(task.cam, task.frame_a) == task.instance_id
        img_b = make_remove(img_a, mask) if task.arm == "remove" else make_blur(img_a, mask)
        return img_a, img_b, {"region": mask}
    ds_, dcam, df, di, _ = task.donor
    if ds_ not in ios:
        ios[ds_] = SceneIO(ds_)
    dimg, dmask = donor_at(ios[ds_], dcam, df, di, img_a.shape[:2])
    ys, xs = np.nonzero(dmask)
    bbox = (int(ys.min()), int(ys.max()) + 1, int(xs.min()), int(xs.max()) + 1)
    img_b, pasted = make_paste(img_a, dimg, dmask, task.paste_xy[0], task.paste_xy[1], bbox)
    return img_a, img_b, {"region": pasted}


def score_task(task: Task, model, device: str, ios: dict, tag: str, maps_dir: Path) -> dict:
    t0 = time.time()
    img_a, img_b, truth = build_pair(task, ios)
    warp, cert = C.match(model, Image.fromarray(img_a), Image.fromarray(img_b), device)
    maps = C.maps_from_match(warp, cert)
    row: dict = {
        "pair_id": task.pair_id,
        "arm": task.arm,
        "tag": tag,
        "scene": task.scene,
        "cam": task.cam,
        "frame_a": task.frame_a,
        "frame_b": task.frame_b if task.frame_b is not None else task.frame_a,
        "stride": (task.frame_b - task.frame_a) if task.arm == "native" else 0,
        "instance_id": task.instance_id if task.instance_id is not None else "",
        "area_frac_gt": f"{task.area:.5f}" if task.area is not None else "",
        "area_bucket": bucket_of(task.area) if task.area is not None else "",
        "shift_refpx": 0.0 if task.arm != "native" else "",
    }
    if task.donor is not None:
        row.update(
            donor_scene=task.donor[0],
            donor_cam=task.donor[1],
            donor_frame=task.donor[2],
            paste_x=task.paste_xy[0],
            paste_y=task.paste_xy[1],
        )
    row.update(C.scalar_stats(warp, cert))
    row.update(C.spatial_stats(maps))
    if task.arm == "native":
        st = truth["strata"]
        row.update(native_vis_stats(maps, st, truth["occ_detail"]))
        row.update(flow_error_stats(maps, st["ab"], truth["gt"]["ab"]))
        row["romatch_mismatch_ab"] = truth["romatch_mismatch_ab"]
        row["romatch_mismatch_ba"] = truth["romatch_mismatch_ba"]
        nocp_ab = (st["ab"] == OUT_OF_FRAME) | (st["ab"] == OCCLUDED)
        nocp_ba = (st["ba"] == OUT_OF_FRAME) | (st["ba"] == OCCLUDED)
        row.update(C.mask_stats(maps, nocp_ab, nocp_ba))
        row["shift_refpx"] = f"{row['gt_med_vis_ab'] * C.REFPX:.4f}"
        _save_native(maps_dir / f"{task.pair_id}.npz", maps, st, truth["gt"], truth["occ_detail"])
    else:
        region = C.resize_mask_to_grid(truth["region"])
        row.update(region_vis_stats(maps, region, task.arm))
        row.update(C.mask_stats(maps, region, region))
    for k, v in list(row.items()):
        if isinstance(v, float):
            row[k] = f"{v:.6f}"
    row["secs"] = f"{time.time() - t0:.2f}"
    return row


def check_torch_globals(when: str) -> None:
    """Refuse a TF32 process: the probe files were scored at 'highest' precision.

    Called before the model load and again after it, because the romatch import
    and the checkpoint load must not flip anything.
    cudnn.allow_tf32 is printed but not refused: torch defaults it to True and
    the probe and the shipped wrapper ran with that default, so refusing it
    would refuse the reference state itself.
    """
    prec = torch.get_float32_matmul_precision()
    mm = torch.backends.cuda.matmul.allow_tf32
    print(
        f"torch globals ({when}): float32_matmul_precision={prec} matmul.allow_tf32={mm} "
        f"cudnn.allow_tf32={torch.backends.cudnn.allow_tf32}",
        flush=True,
    )
    if prec != "highest" or mm:
        raise SystemExit("refusing to score: TF32 matmul is on")


def repair_csv(path: Path, fields: list[str]) -> int:
    """Make a resumed CSV safe for CsvAppender. Returns the number of bytes dropped.

    A process killed mid-row leaves a last line without its newline. If that
    partial line already holds a complete pair_id, CsvAppender would count the
    pair as done and keep the garbage row, so the partial line is cut off here
    and the pair is scored again. A header that differs from the current field
    list refuses the run (a column change must not append misaligned rows).
    """
    if not path.is_file():
        return 0
    raw = path.read_bytes()
    dropped = 0
    if raw and not raw.endswith(b"\n"):
        keep = raw.rfind(b"\n") + 1
        dropped = len(raw) - keep
        path.write_bytes(raw[:keep])
        print(f"warning: {path.name}: cut a partial last line of {dropped} bytes", flush=True)
    with path.open(newline="", encoding="utf-8") as fh:
        header = next(csv.reader(fh), None)
    if header is not None and header != fields:
        raise SystemExit(f"{path} has a different header than this script writes; move it aside")
    return dropped


# ----------------------------------------------------------------------------- summary


def _read(path: Path) -> list[dict]:
    if not path.is_file():
        return []
    with path.open(newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def _f(x: str) -> float:
    try:
        return float(x)
    except (TypeError, ValueError):
        return float("nan")


def _med(xs) -> float:
    a = np.array([x for x in xs if np.isfinite(x)], dtype=np.float64)
    return float(np.median(a)) if a.size else float("nan")


def summarize(out_dir: Path) -> dict:
    rows = {t: _read(out_dir / f"visibility_{t}.csv") for t in ("base", "r3")}
    res: dict = {"n_rows": {t: len(r) for t, r in rows.items()}, "per_tag": {}, "rules": {}}
    for t, rs in rows.items():
        d: dict = {}
        nat = [r for r in rs if r["arm"] == "native"]
        for col in (
            "auroc_ab",
            "auroc_oof_ab",
            "auroc_occ_ab",
            "auroc_occ_clean_ab",
            "occ_front_frac_ab",
            "occ_near_frac_ab",
            "auroc_ba",
            "auroc_oof_ba",
            "auroc_occ_ba",
            "auroc_occ_clean_ba",
            "cert_cp_ab",
            "cert_nocp_ab",
            "conf_frac_nocp_ab",
            "epe_med_vis_conf_ab",
        ):
            vals = [_f(r.get(col, "")) for r in nat]
            d[f"native_{col}"] = {
                "median": _med(vals),
                "n": int(np.isfinite(vals).sum()) if vals else 0,
            }
        d["native_romatch_mismatch_max"] = max(
            (_f(r["romatch_mismatch_ab"]) for r in nat), default=float("nan")
        )
        for arm in ("remove", "paste", "blur_null"):
            ar = [r for r in rs if r["arm"] == arm]
            for col in (
                "auroc_ab",
                "auroc_region_ab",
                "auroc_region_band2_ab",
                "auroc_ba",
                "cert_cp_ab",
                "cert_nocp_ab",
                "conf_frac_nocp_ab",
            ):
                vals = [_f(r.get(col, "")) for r in ar]
                d[f"{arm}_{col}"] = {
                    "median": _med(vals),
                    "n": int(np.isfinite(vals).sum()) if vals else 0,
                }
        res["per_tag"][t] = d

    def rule(name: str, value: float, op: str, thr: float, n: int) -> None:
        ok = bool(np.isfinite(value) and (value >= thr if op == ">=" else value <= thr))
        res["rules"][name] = {"value": value, "op": op, "threshold": thr, "n": n, "pass": ok}

    r3 = {r["pair_id"]: r for r in rows["r3"]}
    base = {r["pair_id"]: r for r in rows["base"]}
    for col, thr in (("auroc_oof_ab", 0.90), ("auroc_occ_ab", 0.75)):
        v = [_f(r[col]) for r in r3.values() if r["arm"] == "native"]
        rule(f"native_r3_median_{col}", _med(v), ">=", thr, int(np.isfinite(v).sum()))
        diffs = [
            _f(r3[p][col]) - _f(base[p][col]) for p in r3 if p in base and r3[p]["arm"] == "native"
        ]
        rule(
            f"native_r3_minus_base_median_{col}",
            _med(diffs),
            ">=",
            -0.02,
            int(np.isfinite(diffs).sum()),
        )
        # the unpaired reading, median(r3) - median(base), for reference only (the rule is paired)
        vb = [_f(r[col]) for r in base.values() if r["arm"] == "native"]
        res.setdefault("info_unpaired", {})[f"native_median_r3_minus_median_base_{col}"] = _med(
            v
        ) - _med(vb)
    # band-excluded occluded AUROC, a diagnostic next to the rule (never part of it)
    for t, by_id in (("r3", r3), ("base", base)):
        v = [_f(r.get("auroc_occ_clean_ab", "")) for r in by_id.values() if r["arm"] == "native"]
        res.setdefault("info_occ_clean", {})[f"native_{t}_median_auroc_occ_clean_ab"] = _med(v)

    def remove_stats(by_id: dict) -> tuple[list[float], list[float]]:
        rem = [
            r
            for r in by_id.values()
            if r["arm"] == "remove" and _f(r["area_frac_gt"]) >= AREA_SPLIT
        ]
        aurocs = [_f(r["auroc_ab"]) for r in rem]
        diffs = []
        for r in rem:
            pid = r["pair_id"].replace("vis_remove_", "vis_blur_null_", 1)
            if pid in by_id:
                diffs.append(_f(r["auroc_ab"]) - _f(by_id[pid]["auroc_region_ab"]))
        return aurocs, diffs

    v, diffs = remove_stats(r3)
    rule("remove_ge5pct_r3_median_auroc_ab", _med(v), ">=", 0.80, int(np.isfinite(v).sum()))
    rule(
        "remove_minus_blur_ge5pct_r3_median", _med(diffs), ">=", 0.15, int(np.isfinite(diffs).sum())
    )
    # the same two numbers for base, for reference only (the rules are on r3)
    v, diffs = remove_stats(base)
    res["info_base"] = {
        "remove_ge5pct_median_auroc_ab": _med(v),
        "remove_minus_blur_ge5pct_median": _med(diffs),
        "n": int(np.isfinite(diffs).sum()),
    }
    return res


def json_safe(x):
    """NaN and inf become null, so strict JSON parsers read the summary."""
    if isinstance(x, dict):
        return {k: json_safe(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [json_safe(v) for v in x]
    if isinstance(x, (float, np.floating)):
        return float(x) if np.isfinite(x) else None
    if isinstance(x, np.bool_):
        return bool(x)
    if isinstance(x, np.integer):
        return int(x)
    return x


# ----------------------------------------------------------------------------- main


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--tag", choices=sorted(C.CHECKPOINTS), default="r3")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--limit", type=int, default=None, help="score at most N not-yet-done pairs")
    ap.add_argument("--out-dir", default=str(C.SENS_ROOT))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--arms", default=",".join(ARMS), help="comma list of arms to score")
    ap.add_argument("--scenes", default=None, help="comma list of DEV scenes (default all 15)")
    ap.add_argument("--plan-only", action="store_true", help="print the plan counts and exit")
    ap.add_argument("--summary", action="store_true", help="evaluate the pass rules over both tags")
    args = ap.parse_args()
    out_dir = Path(args.out_dir)

    if args.summary:
        res = summarize(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        text = json.dumps(json_safe(res), indent=2, allow_nan=False)
        (out_dir / "visibility_summary.json").write_text(text, encoding="utf-8")
        print(text)
        return 0 if all(r["pass"] for r in res["rules"].values()) else 1

    scenes = args.scenes.split(",") if args.scenes else C.hypersim_dev_scenes()
    not_dev = [x for x in scenes if not x.startswith(C.DEV_VOLUMES)]
    if not_dev:
        raise SystemExit(f"refusing non-DEV scenes {not_dev} (DEV volumes are {C.DEV_VOLUMES})")
    arms = [a for a in args.arms.split(",") if a]
    bad = [a for a in arms if a not in ARMS]
    if bad:
        raise SystemExit(f"unknown arms {bad}")
    t0 = time.time()
    plan = load_or_build_plan(scenes, args.seed, out_dir)
    counts = {a: sum(1 for t in plan if t.arm == a) for a in ARMS}
    print(
        f"plan: {len(plan)} pairs {counts} over {len(scenes)} scenes ({time.time() - t0:.1f}s)",
        flush=True,
    )
    plan = [t for t in plan if t.arm in arms]
    if args.plan_only:
        for t in plan[:20]:
            print(t.pair_id)
        return 0

    check_torch_globals("before model load")
    csv_path = out_dir / f"visibility_{args.tag}.csv"
    repair_csv(csv_path, FIELDS)
    writer = C.CsvAppender(csv_path, FIELDS)
    todo = [t for t in plan if t.pair_id not in writer.done]
    if args.limit is not None:
        todo = todo[: args.limit]
    print(
        f"{len(plan) - len(todo)} done or skipped, scoring {len(todo)} with tag={args.tag} on {args.device}",
        flush=True,
    )
    if not todo:
        writer.close()
        return 0
    model = C.load_model(args.tag, args.device)
    check_torch_globals("after model load")
    ios = {s: SceneIO(s) for s in scenes}
    maps_dir = out_dir / f"visibility_maps_{args.tag}"
    for i, task in enumerate(todo):
        row = score_task(task, model, args.device, ios, args.tag, maps_dir)
        writer.write(row)
        writer.flush()
        print(
            f"[{i + 1}/{len(todo)}] {row['pair_id']} auroc_ab={row.get('auroc_ab', '')} "
            f"oof={row.get('auroc_oof_ab', '')} occ={row.get('auroc_occ_ab', '')} "
            f"region={row.get('auroc_region_ab', '')} cov={row['coverage_ab']} secs={row['secs']}",
            flush=True,
        )
    writer.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
