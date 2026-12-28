"""Per-scene label audit for downloaded Hypersim training scenes (tranche 3).

Applies the checks of the 2026-10-11 ground-truth audit that are decidable per scene, through
the training loader itself (``scripts/training/hypersim_pairs.py``), on CPU:

C1 complete   sentinel present, every kept modality for every frame of every camera, frame
              counts equal Apple's official-train public counts (``--split-csv``, optional).
C2 camera     the scene has an entry in configs/hypersim_cameras.json; M is finite and
              invertible; K_eff is a finite pinhole and R_eff a rotation.
C3 keyframe   cameras whose keyframe orientations are not rotations (the keyframe-0
              corruption): the loader index must contain no pair touching such a frame.
C4 labels     on a sample of index pairs (native cell, no paste): images, K, T_1to2 and depth
              finite, depth >= 0, T_1to2 rotation orthonormal.
C5 semantic   share of semantic == -1 pixels; the loader keeps their finite depth (the -1
              pixels with finite raw depth must have loader depth > 0), which is the failure.
              Until 18:07 on 2026-10-17 the scene also failed above 50 % unlabelled pixels (a
              proxy set from ai_039_010; 11 tranche-3 scenes); C7's per-pair evidence replaced
              it, the share is reported for information.
C6 convention  luminance ZNCC between image A and image B warped by the GT depth, K_eff and
              T_1to2 over covisible, depth-consistent pixels (the audit's albedo-ZNCC test of
              the camera convention, here on the final image); for non-default lenses the
              default-lens ZNCC is reported next to it. The final-image test fails below
              ZNCC_MIN or when fewer than VALID_MIN of the pixels are covisible and
              depth-consistent; such a failure is adjudicated by C6a (changelog 2026-10-17
              20:38: final images carry reflections and lighting, so they are a proxy).
C6a albedo    the same pairs, labels and covisibility mask as C6 with the luminance of the
              diffuse-reflectance images (albedo_item, the 2026-10-11 albedo check); a C6
              failure passes iff the median albedo ZNCC is at least ALBEDO_ZNCC_MIN.
C7 m1 pairs   the ai_039_010 signature, tested per index pair: on every native index pair of the scene
              (or a keyed sample, --c7-pairs), built exactly as the round-1 recipe builds them
              (configs/recipes: 640 x 640, nearest-exact depth resize, epsilon rescale), the
              training label's cross-frame depth gate (romatch get_gt_warp with the recipe's loss
              depth read and its default relative threshold, which RobustLosses never overrides)
              over the pixels of frame A with depth that land inside frame B. A PAIR fails when
              more than C7_M1_SHARE of those pixels are semantic -1 and their pass rate is below
              C7_RATE_RATIO times the labelled pixels' rate; it is undecided (and kept) when
              nothing lands in B or, with more than C7_M1_SHARE -1 pixels, no labelled pixel does.
              No scene verdict: failing pairs are dropped from training one by one through
              configs/hypersim_pair_exclusions.json (--pair-exclusions-out writes it), so C7
              never fails a scene. History: a scene-pooled rule (17:45) and a 10 %-of-pairs
              scene rule on 48 keyed pairs (17:59) both let the control ai_039_010 through (pooled
              -1 rate 0.661 vs labelled 0.915; 2 of 34 decidable sampled pairs failing), although
              its pair 24 -> 25 reproduces the 2026-10-11 signature (0.000 vs 0.679).

Usage (CPU only; run from the repo root):
  GCONBENCH_DATA_ROOT=<data root> python scripts/gt_audit/hypersim_scene_audit.py \
      --out runs/gt_audit/hypersim_tranche3 [--scenes ai_002_003 ... | --tranches 1 2 3] \
      [--training-only] [--checks all|C6|C7] [--c7-pairs N] [--workers N] [--split-csv <csv>] \
      [--pair-exclusions-out configs/hypersim_pair_exclusions.json]
Exit status 1 when any scene fails a check (a failing scene is excluded by hand in
configs/training_exclusions.json with the reason, as ai_039_010).
"""

from __future__ import annotations

import os

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"  # CPU only; an empty value would unset it on Windows

import argparse
import datetime
import inspect
import json
import random
import sys
import warnings
from concurrent.futures import ProcessPoolExecutor
from fractions import Fraction
from pathlib import Path

import h5py
import numpy as np
import torch
from PIL import Image
from torch.nn import functional as tnf

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "scripts" / "training"))
sys.path.insert(0, str(REPO / "scripts"))

import hypersim_pairs as hp  # noqa: E402
import label_fixes as lfx  # noqa: E402
from romatch.utils.utils import get_gt_warp  # noqa: E402
from sampling import stream_seed  # noqa: E402
from training_exclusions import load_exclusions  # noqa: E402

import build_hypersim_cameras as bhc  # noqa: E402

KEEP = (
    "color",
    "diffuse_illumination",
    "diffuse_reflectance",
    "residual",
    "depth_meters",
    "normal_cam",
    "semantic",
    "semantic_instance",
)
ZNCC_MIN = 0.8
VALID_MIN = 0.2
ALBEDO_ZNCC_MIN = 0.95  # C6a, pre-registered 2026-10-17 20:38 (2026-10-11: 0.781 vs 0.994)
DEPTH_REL_TOL = 0.05
HT, WT = 480, 640
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
DEFAULT_M = np.array(json.loads(bhc.CAMERAS_JSON.read_text())["scenes"]["ai_001_001"])

# C7 (rule pre-registered 2026-10-17 17:59): thresholds, sample, the recipe whose labels it checks
C7_M1_SHARE = Fraction(5, 100)  # a pair with MORE than this share of -1 pixels in B is tested
C7_RATE_RATIO = Fraction(1, 2)  # it fails when the -1 pass rate is below this times the labelled
C7_PAIRS: int | None = None  # None = every index pair (18:07); an int = a keyed sample
PAIR_EXCLUSIONS = REPO / "configs" / "hypersim_pair_exclusions.json"
TRAINING_EXCLUSIONS = REPO / "configs" / "training_exclusions.json"
# 18:07 sanity bound: above this share of failing pairs (of all tested index pairs, decided or
# not) the defect would be too common to be the data; nothing is written
PAIR_FAIL_BOUND = Fraction(5, 100)
C7_SEED = 20261017
C7_RECIPE = REPO / "configs" / "recipes" / "v2_round1_native.json"
C7_RECIPE_KEYS = ("ht", "wt", "depth_resize", "mask_resize", "epsilon_rescale", "loss_depth_read")
# RobustLosses stores relative_depth_error_threshold but never passes it to get_gt_warp (also
# not in the GeoWarp patch), so the training gate is get_gt_warp's own default
GATE_REL_DEPTH = inspect.signature(get_gt_warp).parameters["relative_depth_error_threshold"].default
C7_COUNT_KEYS = ("pixels", "m1_pixels", "m1_in_b", "m1_pass", "labelled_in_b", "labelled_pass")
# hypersim_scene_split (train_geowarp.py): per tranche file, the scenes with a sentinel, the
# last HS_VAL_PER_TRANCHE of them val; repeated here so the audit needs no trainer import
HS_VAL_PER_TRANCHE = 3


def _gray(im: torch.Tensor) -> torch.Tensor:
    """Normalised romatch image tensor (3,H,W) back to luminance (H,W)."""
    rgb = (im * STD + MEAN).clamp(0, 1)
    return 0.299 * rgb[0] + 0.587 * rgb[1] + 0.114 * rgb[2]


def warp_zncc(item: dict) -> tuple[float, float]:
    """(ZNCC, valid share) of image A against image B warped with the item's GT labels."""
    k = item["K1"].double()
    t = item["T_1to2"].double()
    da, db = item["im_A_depth"].double(), item["im_B_depth"].double()
    h, w = da.shape
    j, i = torch.meshgrid(torch.arange(h).double(), torch.arange(w).double(), indexing="ij")
    pix = torch.stack([i + 0.5, j + 0.5, torch.ones_like(i)], -1)
    x1 = (pix @ torch.linalg.inv(k).T) * da[..., None]
    x2 = x1 @ t[:3, :3].T + t[:3, 3]
    z2 = x2[..., 2]
    uv = (x2 @ k.T)[..., :2] / z2.clamp(min=1e-9)[..., None]
    inb = (uv[..., 0] >= 0) & (uv[..., 0] < w) & (uv[..., 1] >= 0) & (uv[..., 1] < h)
    grid = torch.stack([2 * uv[..., 0] / w - 1, 2 * uv[..., 1] / h - 1], -1)[None].float()
    gb = _gray(item["im_B"])[None, None]
    wb = tnf.grid_sample(gb, grid, mode="bilinear", padding_mode="zeros", align_corners=False)[0, 0]
    zb = tnf.grid_sample(
        db[None, None].float(), grid, mode="nearest", padding_mode="zeros", align_corners=False
    )[0, 0].double()
    ok = (da > 0) & (z2 > 0) & inb & (zb > 0) & ((zb - z2).abs() < DEPTH_REL_TOL * z2)
    share = float(ok.double().mean())
    if int(ok.sum()) < 100:
        return float("nan"), share
    a = _gray(item["im_A"])[ok].double()
    b = wb[ok].double()
    a, b = a - a.mean(), b - b.mean()
    return float((a * b).sum() / (a.norm() * b.norm()).clamp(min=1e-12)), share


# ---- C7: semantic -1 pixels against the training label's cross-frame depth gate ----


def load_c7_recipe(path: Path | None = None) -> dict:
    """The label-relevant keys of a v2 recipe file (default: round 1)."""
    data = json.loads(Path(path or C7_RECIPE).read_text(encoding="utf-8"))
    return {k: data[k] for k in C7_RECIPE_KEYS}


def c7_picks(scene: str, n_index: int, n_pairs: int | None) -> list[int]:
    """Sorted index positions C7 tests: every pair when ``n_pairs`` is None or not below the
    index size, else a draw keyed on (C7_SEED, scene), so a scene's sample does not depend on
    what else is audited."""
    if n_pairs is None or n_index <= n_pairs:
        return list(range(n_index))
    rng = random.Random(stream_seed(C7_SEED, "C7", scene))
    return sorted(rng.sample(range(n_index), n_pairs))


def c7_pair_counts(item: dict, sem_a: torch.Tensor, depth_read: str) -> dict[str, int]:
    """C7 pixel counts of one training item (after the recipe's epsilon rescale) with frame A's
    semantic labels on the same grid. "in_b": A has depth (the loader writes 0 for non-finite),
    the warp lands inside B by romatch's own covisible test, and the point is in front of B
    (romatch does not test that; a point behind B can still project inside it). "pass": in_b
    and the label's validity (get_gt_warp's prob, whose remaining factor is the relative depth
    gate), read with ``depth_read`` exactly as the patched RobustLosses reads it."""
    da, db = item["im_A_depth"], item["im_B_depth"]
    h, w = da.shape
    if tuple(sem_a.shape) != (h, w):
        raise ValueError(f"semantic grid {tuple(sem_a.shape)} differs from the depth grid {(h, w)}")
    x2, prob = get_gt_warp(
        da[None],
        db[None],
        item["T_1to2"][None],
        item["K1"][None],
        item["K2"][None],
        depth_interpolation_mode=depth_read,
        H=h,
        W=w,
    )
    x2 = x2[0].double()
    px, py = w * (x2[..., 0] + 1) / 2, h * (x2[..., 1] + 1) / 2
    inside = (px > 0) & (px < w - 1) & (py > 0) & (py < h - 1)  # warp_kpts' covisible test
    k, t = item["K1"].double(), item["T_1to2"].double()
    j, i = torch.meshgrid(
        torch.arange(h, dtype=torch.double), torch.arange(w, dtype=torch.double), indexing="ij"
    )
    pix = torch.stack([i + 0.5, j + 0.5, torch.ones_like(i)], -1)
    x1 = (pix @ torch.linalg.inv(k).T) * da.double()[..., None]
    z2 = x1 @ t[2, :3] + t[2, 3]
    in_b = (da > 0) & inside & (z2 > 0)
    passed = in_b & (prob[0] > 0.5)
    m1 = sem_a == -1
    return {
        "pixels": h * w,
        "m1_pixels": int(m1.sum()),
        "m1_in_b": int((in_b & m1).sum()),
        "m1_pass": int((passed & m1).sum()),
        "labelled_in_b": int((in_b & ~m1).sum()),
        "labelled_pass": int((passed & ~m1).sum()),
    }


def _frac(num: int, den: int) -> Fraction | None:
    return Fraction(num, den) if den else None


def _as_float(x: Fraction | None) -> float | None:
    return None if x is None else float(x)


def c7_rates(c: dict) -> dict:
    """C7 counts with their shares and pass rates (None where a denominator is 0):
    m1_share over all frame-A pixels, m1_share_in_b over the frame-A pixels that land in B
    (the share the rule tests), and the gate pass rate of -1 and of labelled pixels in B."""
    in_b = c["m1_in_b"] + c["labelled_in_b"]
    return {
        "m1_share": _as_float(_frac(c["m1_pixels"], c["pixels"])),
        "m1_share_in_b": _as_float(_frac(c["m1_in_b"], in_b)),
        "m1_pass_rate": _as_float(_frac(c["m1_pass"], c["m1_in_b"])),
        "labelled_pass_rate": _as_float(_frac(c["labelled_pass"], c["labelled_in_b"])),
        **{k: int(c[k]) for k in C7_COUNT_KEYS},
    }


def c7_pair_verdict(c: dict) -> tuple[str, dict]:
    """("pass" | "fail" | "undecided", detail) of one pair by the 17:59 rule, in exact
    arithmetic: the pair fails iff more than C7_M1_SHARE of its frame-A pixels that land in B are
    -1 and their gate pass rate is below C7_RATE_RATIO times the labelled pixels' rate.
    Undecided: nothing lands in B, or the -1 share is above C7_M1_SHARE and no labelled pixel
    lands in B (no reference rate)."""
    detail = c7_rates(c)
    in_b = c["m1_in_b"] + c["labelled_in_b"]
    if not in_b:
        return "undecided", detail
    if Fraction(c["m1_in_b"], in_b) <= C7_M1_SHARE:
        return "pass", detail
    if not c["labelled_in_b"]:
        return "undecided", detail
    m1_rate = Fraction(c["m1_pass"], c["m1_in_b"])
    lab_rate = Fraction(c["labelled_pass"], c["labelled_in_b"])
    return ("fail" if m1_rate < C7_RATE_RATIO * lab_rate else "pass"), detail


def c7_tally(pair_verdicts: list[str]) -> dict:
    """Pair counts of one scene: tested, failing, passing, undecided, and the failing share of
    the decided pairs (information; no scene verdict since 18:07)."""
    unknown = set(pair_verdicts) - {"pass", "fail", "undecided"}
    if unknown:
        raise ValueError(f"unknown pair verdicts {sorted(unknown)}")
    n_fail, n_pass = pair_verdicts.count("fail"), pair_verdicts.count("pass")
    return {
        "pairs": len(pair_verdicts),
        "failing_pairs": n_fail,
        "passing_pairs": n_pass,
        "undecided_pairs": len(pair_verdicts) - n_fail - n_pass,
        "failing_share_of_decided": _as_float(_frac(n_fail, n_fail + n_pass)),
    }


def _h5_shape(path: Path) -> tuple[int, ...]:
    with h5py.File(path, "r") as f:
        return tuple(f["dataset"].shape)


def c7_scene(
    scene: str, root: Path, n_pairs: int | None, recipe: dict, exclusions: Path | None
) -> dict:
    """C7 on one scene: the tally (c7_tally), pooled counts and rates (information), and every
    tested pair with its loader identity (cam, a, b), verdict and counts. Items come from the
    training loader built with the recipe's grid and depth resize (native cell, no paste: the
    paste mask is a separate label mechanism; no pair exclusions, so every pair is tested);
    frame A's semantic map goes through the loader's own depth op, so each training pixel
    carries the label of the one source pixel its depth came from."""
    if recipe["depth_resize"] != "nearest-exact":
        raise ValueError("C7 needs the nearest-exact depth resize: only then a pixel has one label")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        ds = hp.HypersimPairs(
            root,
            [scene],
            ht=recipe["ht"],
            wt=recipe["wt"],
            cells={"native": 1.0},
            paste_p=0.0,
            depth_resize=recipe["depth_resize"],
            mask_resize=recipe["mask_resize"],
            exclusions=exclusions,
        )
    picks = c7_picks(scene, len(ds.index), n_pairs)
    total = dict.fromkeys(C7_COUNT_KEYS, 0)
    per_pair = []
    for i in picks:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            item = ds[i]
        if recipe["epsilon_rescale"] == "on":
            item = lfx.rescale_item(item)
        _, cam, fa, fb = ds.index[i]
        _, _, geom = ds._paths(scene, cam, fa)
        sem_path = geom / f"frame.{fa:04d}.semantic.hdf5"
        depth_shape = _h5_shape(geom / f"frame.{fa:04d}.depth_meters.hdf5")
        sem = hp._h5(sem_path)
        if sem.shape != depth_shape:
            raise ValueError(f"{sem_path}: shape {sem.shape} differs from depth {depth_shape}")
        sem_t = ds.depth_ops((torch.from_numpy(sem.astype(np.float32))[None, None],))[0][0, 0]
        c = c7_pair_counts(item, sem_t, recipe["loss_depth_read"])
        v, _ = c7_pair_verdict(c)
        per_pair.append({"index": i, "cam": cam, "a": fa, "b": fb, "verdict": v, **c})
        for k in C7_COUNT_KEYS:
            total[k] += c[k]
    return {
        **c7_tally([p["verdict"] for p in per_pair]),
        **c7_rates(total),  # pooled over the tested pairs, for information only
        "n_index_pairs": len(ds.index),
        "gate_rel_depth_threshold": GATE_REL_DEPTH,
        **{f"recipe_{k}": recipe[k] for k in C7_RECIPE_KEYS},
        "per_pair": per_pair,
    }


def c7_totals(results: list[dict]) -> dict:
    """C7 pair counts summed over the scenes of an audit run."""
    keys = ("pairs", "failing_pairs", "passing_pairs", "undecided_pairs")
    tot = dict.fromkeys(keys, 0)
    for r in results:
        d = r["checks"].get("C7_m1_pairs", {}).get("detail")
        if isinstance(d, dict):
            for k in keys:
                tot[k] += d[k]
    tot["failing_share_of_tested"] = (
        tot["failing_pairs"] / tot["pairs"] if tot["pairs"] else float("nan")
    )
    return tot


def _runs_relative(path: Path) -> str:
    """A run path from its ``runs`` component on (configs carry no absolute paths)."""
    parts = Path(path).parts
    lower = [p.lower() for p in parts]
    return "/".join(parts[lower.index("runs") :]) if "runs" in lower else Path(path).name


def _today() -> str:
    return datetime.date.today().isoformat()


def pair_exclusions_doc(results: list[dict], source: str, date: str) -> dict:
    """configs/hypersim_pair_exclusions.json from audit results: one entry per failing C7 pair
    in the loader's index identity (scene, camera, frame_a -> frame_b, the direction the
    native and crossed cells use), with the pair's -1 share in B and both pass rates."""
    pairs, scenes, n_tested = [], [], 0
    for r in results:
        c7 = r["checks"].get("C7_m1_pairs")
        if not c7 or not isinstance(c7.get("detail"), dict):
            continue
        d = c7["detail"]
        scenes.append(r["scene"])
        n_tested += d["pairs"]
        for p in d["per_pair"]:
            if p["verdict"] != "fail":
                continue
            rates = c7_rates(p)
            pairs.append(
                {
                    "scene": r["scene"],
                    "camera": p["cam"],
                    "frame_a": p["a"],
                    "frame_b": p["b"],
                    "m1_share_in_b": rates["m1_share_in_b"],
                    "m1_pass_rate": rates["m1_pass_rate"],
                    "labelled_pass_rate": rates["labelled_pass_rate"],
                }
            )
    pairs.sort(key=lambda e: (e["scene"], e["camera"], e["frame_a"], e["frame_b"]))
    rule = (
        f"A Hypersim index pair (frame_a -> frame_b) fails C7 when more than "
        f"{float(C7_M1_SHARE):.0%} of its frame-A pixels that land in frame B are semantic -1 "
        f"and their pass rate under the training label's cross-frame depth gate is below "
        f"{float(C7_RATE_RATIO):g} times the labelled pixels' pass rate (gate: romatch "
        f"get_gt_warp, relative depth threshold {GATE_REL_DEPTH}, round-1 recipe labels)."
    )
    return {
        "_doc": "Index pairs dropped from Hypersim TRAINING by HypersimPairs at index build when "
        "the recipe key hypersim_pair_exclusions is true (v1: --hypersim-pair-exclusions): the "
        "ai_039_010 signature, semantic -1 depth that disagrees across frames, tested per pair "
        "on every index pair of every Hypersim training scene (tranches 1 to 3, the 11 C5-only "
        "scenes included; docs/training_data_plan.md changelog 2026-10-17 18:07; the scenes "
        "the C6a albedo adjudication of 20:38 readmitted included, the one it excluded left "
        "out). Undecided pairs (nothing of frame A lands in B, or no labelled pixel does) are "
        "kept. Written by scripts/gt_audit/hypersim_scene_audit.py --pair-exclusions-out "
        "(--from-audits --training-only when it combines several audit runs).",
        "rule": rule,
        "date": date,
        "source": source,
        "scenes_tested": len(scenes),
        "index_pairs_tested": n_tested,
        "pairs": pairs,
    }


def tranche_scenes(tranches: list[int], cfg_dir: Path, root: Path) -> list[tuple[str, int, str]]:
    """(scene, tranche, role) for the scenes of configs/hypersim_train_tranche{N}.json, in
    tranche then file order; role "train" or "val" by hypersim_scene_split's rule over the
    scenes with a sentinel, "absent" for a scene without one."""
    out: list[tuple[str, int, str]] = []
    for n in tranches:
        path = Path(cfg_dir) / f"hypersim_train_tranche{n}.json"
        scenes = json.loads(path.read_text(encoding="utf-8"))["scenes"]
        present = [s for s in scenes if (Path(root) / s / ".downloaded").is_file()]
        val = set(present[-HS_VAL_PER_TRANCHE:])
        for s in scenes:
            role = "absent" if s not in present else ("val" if s in val else "train")
            out.append((s, n, role))
    return out


def albedo_item(ds, i: int, item: dict | None = None) -> dict:
    """``ds[i]`` (or the given item of that index) with both images replaced by the frames'
    diffuse reflectance, read and processed exactly as the loader processes the final images
    (nan_to_num, _tonemap_hdr, the loader's resize and ImageNet normalisation). Depth, K and
    T_1to2 are the item's own, so warp_zncc keeps its pairs and covisibility mask: the
    albedo check of the 2026-10-11 audit, which no view-dependent appearance can confound."""
    item = ds[i] if item is None else item
    scene, cam, fa, fb = ds.index[i]
    _, final, _ = ds._paths(scene, cam, fa)
    ims = []
    for f in (fa, fb):
        refl = hp._h5(final / f"frame.{f:04d}.diffuse_reflectance.hdf5").astype(np.float32)
        ims.append(Image.fromarray(hp._tonemap_hdr(np.nan_to_num(refl))))
    im_a, im_b = ds.im_ops(tuple(ims))
    return {**item, "im_A": im_a, "im_B": im_b}


def c6_verdict(final_zncc: float, valid_share: float, albedo_zncc: float) -> tuple[bool, str]:
    """(pass, decided_by) of C6 (changelog 2026-10-17 20:38): the final-image test decides when
    it passes; when it fails, the albedo ZNCC (C6a) decides, pass iff >= ALBEDO_ZNCC_MIN (NaN
    fails). Final images carry reflections and lighting, so C6 alone is a proxy."""
    if final_zncc >= ZNCC_MIN and valid_share >= VALID_MIN:
        return True, "final_image"
    return bool(albedo_zncc >= ALBEDO_ZNCC_MIN), "albedo"


def official_counts(split_csv: Path | None) -> dict[str, dict[str, int]] | None:
    return bhc.read_train_frames(split_csv) if split_csv else None


def check_complete(sdir: Path, expected: dict[str, int] | None) -> list[str]:
    problems: list[str] = []
    if not (sdir / ".downloaded").is_file():
        return ["no .downloaded sentinel"]
    cams = sorted(sdir.glob("images/scene_cam_*_geometry_hdf5"))
    if not cams:
        return ["no camera geometry directories"]
    seen = {}
    for g in cams:
        cam = g.name.split("scene_")[1].split("_geometry")[0]
        frames = sorted(int(p.name.split(".")[1]) for p in g.glob("frame.*.depth_meters.hdf5"))
        seen[cam] = len(frames)
        for mod in KEEP:
            d = (
                sdir
                / "images"
                / (f"scene_{cam}_geometry_hdf5" if mod in KEEP[4:] else f"scene_{cam}_final_hdf5")
            )
            n = len(list(d.glob(f"frame.*.{mod}.hdf5")))
            if n != len(frames):
                problems.append(f"{cam}: {mod} has {n} files for {len(frames)} depth frames")
        for f in ("camera_keyframe_positions.hdf5", "camera_keyframe_orientations.hdf5"):
            if not (sdir / "_detail" / cam / f).is_file():
                problems.append(f"{cam}: missing _detail/{f}")
    if not (sdir / "_detail" / "metadata_scene.csv").is_file():
        problems.append("missing _detail/metadata_scene.csv")
    if expected is not None and seen != expected:
        problems.append(f"frame counts {seen} differ from Apple's official-train public {expected}")
    return problems


def audit_scene(
    scene: str,
    root: Path,
    expected: dict[str, int] | None,
    n_pairs: int,
    checks: str = "all",
    c7_pairs: int | None = C7_PAIRS,
    recipe: dict | None = None,
    exclusions: Path | None = None,
) -> dict:
    """C1, then C2 to C6 with C6a (checks "all" or "C6"), then C7 (checks "all" or "C7").
    ``exclusions``: the exclusions file the
    loaders read (main passes an empty one so that excluded scenes are audited too). C7 is
    pair-level: it records the tally and never fails the scene (failing pairs are excluded
    one by one); it fails only when it cannot be computed."""
    sdir = root / scene
    res: dict = {"scene": scene, "checks": {}, "failures": []}

    def record(name: str, ok: bool, detail) -> None:
        res["checks"][name] = {"ok": bool(ok), "detail": detail}
        if not ok:
            res["failures"].append(f"{name}: {detail}")

    problems = check_complete(sdir, expected)
    record("C1_complete", not problems, problems or "ok")
    if problems:
        return res
    if checks in ("all", "C6"):
        _checks_c2_to_c6(scene, sdir, root, n_pairs, exclusions, record, res)
    if checks == "C6":
        return res
    try:
        c7 = c7_scene(scene, root, c7_pairs, recipe or load_c7_recipe(), exclusions)
    except ValueError as e:  # an empty index, a semantic map off the depth grid
        record("C7_m1_pairs", False, f"not computable: {e}")
        return res
    record("C7_m1_pairs", True, c7)
    return res


def _checks_c2_to_c6(scene, sdir, root, n_pairs, exclusions, record, res) -> None:
    cams = hp.load_scene_cameras()
    m = cams.get(scene)
    if m is None:
        record("C2_camera", False, "no entry in configs/hypersim_cameras.json")
        return
    try:
        k_eff, r_eff = hp.scene_camera(m, 1024, 768)
        ok = bool(
            np.isfinite(m).all()
            and abs(np.linalg.det(m)) > 1e-6
            and np.isfinite(k_eff).all()
            and np.abs(r_eff @ r_eff.T - np.eye(3)).max() < 1e-9
            and np.linalg.det(r_eff) > 0
        )
        default = bool(np.allclose(m, DEFAULT_M, atol=1e-12))
        detail = {
            "default_lens": default,
            "r_eff_deg": float(np.degrees(np.arccos(np.clip((np.trace(r_eff) - 1) / 2, -1, 1)))),
        }
    except Exception as e:
        ok, default, detail = False, False, f"scene_camera raised {e!r}"
    record("C2_camera", ok, detail)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        ds = hp.HypersimPairs(
            root,
            [scene],
            ht=HT,
            wt=WT,
            cells={"native": 1.0},
            paste_p=0.0,
            exclusions=exclusions,
        )
    # C3 keyframe guard
    bad_by_cam: dict[str, list[int]] = {}
    for g in sorted((sdir / "images").glob("scene_cam_*_geometry_hdf5")):
        cam = g.name.split("scene_")[1].split("_geometry")[0]
        o = hp._h5(sdir / "_detail" / cam / "camera_keyframe_orientations.hdf5")
        bad = sorted(hp.corrupt_keyframes(o))
        if bad:
            bad_by_cam[cam] = bad
    touching = [
        e for e in ds.index if e[2] in bad_by_cam.get(e[1], ()) or e[3] in bad_by_cam.get(e[1], ())
    ]
    record(
        "C3_keyframe_guard",
        not touching,
        {"corrupt_keyframes": bad_by_cam, "pairs_touching": len(touching)},
    )
    res["n_index_pairs"] = len(ds.index)
    if not ds.index:
        record("C4_labels", False, "empty index")
        return

    # sample: evenly spread over the index, both strides appear
    picks = sorted({round(x) for x in np.linspace(0, len(ds.index) - 1, n_pairs)})
    fin_bad, t_bad = [], []
    zn_off, zn_def, v_off, unl, kept_depth = [], [], [], [], []
    za_off, za_def = [], []  # C6a: the same pairs on the diffuse-reflectance images
    for i in picks:
        it = ds[i]
        for key in ("im_A", "im_B", "K1", "T_1to2", "im_A_depth", "im_B_depth"):
            if not torch.isfinite(it[key]).all():
                fin_bad.append(f"{i}:{key}")
        if (it["im_A_depth"] < 0).any() or (it["im_B_depth"] < 0).any():
            fin_bad.append(f"{i}:negative depth")
        r = it["T_1to2"][:3, :3].double()
        if (r @ r.T - torch.eye(3, dtype=torch.double)).abs().max() > 1e-4 or torch.det(r) < 0.99:
            t_bad.append(i)
        z, v = warp_zncc(it)
        zn_off.append(z)
        v_off.append(v)
        za_off.append(warp_zncc(albedo_item(ds, i, it))[0])  # C6a, same pair and mask
        # C5 on frame a of the pair
        _, cam, a, _ = ds.index[i]
        _, _, geom = ds._paths(scene, cam, a)
        sem = hp._h5(geom / f"frame.{a:04d}.semantic.hdf5")
        raw = hp._h5(geom / f"frame.{a:04d}.depth_meters.hdf5")
        unl.append(float((sem == -1).mean()))
        neg1_fin = (sem == -1) & np.isfinite(raw) & (raw > 0)
        if neg1_fin.any():
            zl = ds._depth_z(geom, a, hp.scene_camera(m, raw.shape[1], raw.shape[0])[0])
            kept_depth.append(float((zl[neg1_fin] > 0).mean()))
        # default-lens comparison on non-default scenes
        if not default:
            saved = ds._scene_m[scene], dict(ds._cam_cache)
            ds._scene_m[scene] = DEFAULT_M
            ds._cam_cache.clear()
            it_def = ds[i]
            zd, _ = warp_zncc(it_def)
            za_def.append(warp_zncc(albedo_item(ds, i, it_def))[0])
            ds._scene_m[scene], ds._cam_cache = saved[0], saved[1]
            zn_def.append(zd)
    record(
        "C4_labels",
        not fin_bad and not t_bad,
        {"pairs": len(picks), "nonfinite": fin_bad, "bad_rotation": t_bad},
    )
    unl_mean = float(np.mean(unl))
    kd = float(np.mean(kept_depth)) if kept_depth else None
    record(
        "C5_semantic_m1",
        kd is None or kd > 0.999,  # the share is information since 18:07 (C7 per pair)
        {
            "unlabelled_share_mean": unl_mean,
            "unlabelled_share_max": float(np.max(unl)),
            "m1_finite_depth_kept": kd,
        },
    )
    zo, vo, zao = _nanmedian(zn_off), float(np.median(v_off)), _nanmedian(za_off)
    ok, decided_by = c6_verdict(zo, vo, zao)
    detail = {
        "zncc_official_median": zo,
        "valid_share_median": vo,
        "default_lens": default,
        "zncc_albedo_official_median": zao,
        "final_image_ok": bool(zo >= ZNCC_MIN and vo >= VALID_MIN),
        "decided_by": decided_by,
    }
    if zn_def:
        detail["zncc_default_lens_median"] = _nanmedian(zn_def)
        detail["zncc_albedo_default_lens_median"] = _nanmedian(za_def)
    record("C6_convention", ok, detail)


def _nanmedian(xs: list[float]) -> float:
    return float("nan") if not xs or np.all(np.isnan(xs)) else float(np.nanmedian(xs))


def _worker_init(threads: int) -> None:
    torch.set_num_threads(threads)


def _audit_job(job: tuple) -> dict:
    scene, tranche, role, kw = job
    r = audit_scene(scene, **kw)
    r["tranche"], r["role"] = tranche, role
    return r


def _line(r: dict) -> str:
    flag = "PASS" if not r["failures"] else "FAIL"
    c6 = r["checks"].get("C6_convention", {}).get("detail", {})
    zo = c6.get("zncc_official_median") if isinstance(c6, dict) else None
    c7 = r["checks"].get("C7_m1_pairs", {})
    d7 = c7.get("detail") if isinstance(c7.get("detail"), dict) else None
    c7s = (
        f"c7 fail/pass/undecided={d7['failing_pairs']}/{d7['passing_pairs']}/"
        f"{d7['undecided_pairs']} of {d7['pairs']}"
        if d7
        else "c7=-"
    )
    return (
        f"{flag} {r['scene']} t{r.get('tranche')} {r.get('role')} pairs={r.get('n_index_pairs')} "
        f"zncc={zo} {c7s} {'; '.join(r['failures'])}"
    )


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    pick = ap.add_mutually_exclusive_group()
    pick.add_argument(
        "--scenes", nargs="*", help="default: the scenes of configs/hypersim_train_tranche3.json"
    )
    pick.add_argument(
        "--tranches",
        nargs="+",
        type=int,
        help="the scenes of configs/hypersim_train_tranche{N}.json, tagged train / val",
    )
    ap.add_argument("--data-root", type=Path, help="default: GCONBENCH_DATA_ROOT")
    ap.add_argument(
        "--split-csv", type=Path, help="metadata_images_split_scene_v1.csv (frame-count check)"
    )
    ap.add_argument("--pairs", type=int, default=6, help="sampled index pairs per scene (C4-C6)")
    ap.add_argument(
        "--checks",
        choices=("all", "C6", "C7"),
        default="all",
        help="all: C1 to C7; C6: C1 to C6 (with the C6a albedo check); C7: C1 and C7 only",
    )
    ap.add_argument(
        "--c7-pairs",
        type=int,
        default=C7_PAIRS,
        help="a keyed sample of N index pairs per scene for C7; default every pair",
    )
    ap.add_argument(
        "--recipe", type=Path, default=C7_RECIPE, help="v2 recipe whose labels C7 checks"
    )
    ap.add_argument(
        "--training-only",
        action="store_true",
        help="with --tranches: only the train scenes the exclusions file does not exclude",
    )
    ap.add_argument(
        "--exclusions-file",
        type=Path,
        default=TRAINING_EXCLUSIONS,
        help="scene exclusions --training-only applies",
    )
    ap.add_argument(
        "--pair-exclusions-out",
        type=Path,
        help="write the failing C7 pairs as a pair-exclusions config (refused above the bound)",
    )
    ap.add_argument(
        "--from-audits",
        nargs="+",
        type=Path,
        help="no audit run: write --pair-exclusions-out from these audit.json files (with "
        "--training-only, only the scenes that are training scenes now)",
    )
    ap.add_argument("--workers", type=int, default=1, help="scene-parallel CPU processes")
    ap.add_argument("--out", type=Path, help="directory for audit.json (an audit run)")
    ap.add_argument("--only-downloaded", action="store_true", help="skip scenes without a sentinel")
    args = ap.parse_args(argv)
    if torch.cuda.is_available():
        raise SystemExit("CPU-only audit, but torch sees a GPU (CUDA_VISIBLE_DEVICES was not -1)")
    if args.from_audits and not args.pair_exclusions_out:
        raise SystemExit("--from-audits writes --pair-exclusions-out")
    if not args.from_audits and not args.out:
        raise SystemExit("an audit run needs --out")
    if args.training_only and not (args.tranches or args.from_audits):
        raise SystemExit("--training-only selects from --tranches or --from-audits")

    from gconbench.utils.paths import data_root

    root = (args.data_root or data_root()) / "hypersim"
    known = sorted(
        int(p.stem.removeprefix("hypersim_train_tranche"))
        for p in (REPO / "configs").glob("hypersim_train_tranche*.json")
    )
    tagged = tranche_scenes(known, REPO / "configs", root)
    tag = {s: (n, role) for s, n, role in tagged}
    if args.from_audits:
        results = merge_audits(
            [json.loads(p.read_text(encoding="utf-8")) for p in args.from_audits]
        )
        if args.training_only:
            results = keep_training(results, tag, load_exclusions("hypersim", args.exclusions_file))
        print(f"{len(results)} scenes from {len(args.from_audits)} audits", flush=True)
        source = "; ".join(_runs_relative(p) for p in args.from_audits)
        return _c7_report(results, args.pair_exclusions_out, source)
    if args.tranches:
        scenes = [s for s, n, _ in tagged if n in args.tranches]
        if args.training_only:
            excluded = load_exclusions("hypersim", args.exclusions_file)
            scenes = [s for s in scenes if tag[s][1] == "train" and s not in excluded]
    else:
        scenes = args.scenes or json.loads(bhc.TRANCHE3.read_text(encoding="utf-8"))["scenes"]
    if args.only_downloaded:
        scenes = [s for s in scenes if (root / s / ".downloaded").is_file()]
    counts = official_counts(args.split_csv)
    recipe = load_c7_recipe(args.recipe)
    args.out.mkdir(parents=True, exist_ok=True)
    # audit every listed scene, also one the exclusions file already drops from training
    no_exclusions = args.out / "no_exclusions.json"
    no_exclusions.write_text('{"hypersim": []}\n', encoding="utf-8")
    print(
        f"{len(scenes)} scenes, checks {args.checks}, C7 on {args.c7_pairs} pairs per scene, "
        f"recipe {args.recipe.name} {recipe}, gate threshold {GATE_REL_DEPTH}",
        flush=True,
    )
    jobs = [
        (
            s,
            *tag.get(s, (None, "none")),
            dict(
                root=root,
                expected=None if counts is None else counts.get(s),
                n_pairs=args.pairs,
                checks=args.checks,
                c7_pairs=args.c7_pairs,
                recipe=recipe,
                exclusions=no_exclusions,
            ),
        )
        for s in scenes
    ]
    results = []
    if args.workers > 1:
        threads = max(1, (os.cpu_count() or 1) // args.workers)
        # the spawned workers import numpy after this: cap their BLAS / OpenMP pools too,
        # or every worker spins a pool per core (oversubscription, 2026-10-17 C7 run)
        for var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
            os.environ[var] = str(threads)
        with ProcessPoolExecutor(args.workers, initializer=_worker_init, initargs=(threads,)) as ex:
            for r in ex.map(_audit_job, jobs):
                results.append(r)
                print(_line(r), flush=True)
    else:
        for job in jobs:
            r = _audit_job(job)
            results.append(r)
            print(_line(r), flush=True)
    (args.out / "audit.json").write_text(json.dumps(results, indent=1) + "\n", encoding="utf-8")
    n_fail = sum(1 for r in results if r["failures"])
    print(
        f"{len(results) - n_fail} pass, {n_fail} fail of {len(results)}; wrote {args.out / 'audit.json'}"
    )
    code = _c7_report(results, args.pair_exclusions_out, _runs_relative(args.out / "audit.json"))
    return code or (1 if n_fail else 0)


def _c7_report(results: list[dict], out: Path | None, source: str) -> int:
    """Print the C7 totals; write the pair-exclusions config to ``out`` unless the failing
    share exceeds PAIR_FAIL_BOUND (then 2, nothing written)."""
    tot = c7_totals(results)
    if tot["pairs"]:
        print(
            f"C7 pairs: {tot['failing_pairs']} failing, {tot['passing_pairs']} passing, "
            f"{tot['undecided_pairs']} undecided of {tot['pairs']} tested "
            f"({tot['failing_share_of_tested']:.4%} failing; sanity bound "
            f"{float(PAIR_FAIL_BOUND):.0%})",
            flush=True,
        )
    if out:
        if tot["pairs"] and Fraction(tot["failing_pairs"], tot["pairs"]) > PAIR_FAIL_BOUND:
            print("SANITY BOUND EXCEEDED: no pair-exclusions file written", flush=True)
            return 2
        doc = pair_exclusions_doc(results, source, _today())
        out.write_text(json.dumps(doc, indent=1) + "\n", encoding="utf-8", newline="\n")
        print(f"wrote {len(doc['pairs'])} pair exclusions to {out}")
    return 0


def merge_audits(result_lists: list[list[dict]]) -> list[dict]:
    """The results of several audit runs in order; a scene audited twice is an error."""
    out, seen = [], set()
    for results in result_lists:
        for r in results:
            if r["scene"] in seen:
                raise ValueError(f"{r['scene']} appears in two audits")
            seen.add(r["scene"])
            out.append(r)
    return out


def keep_training(results: list[dict], tag: dict, excluded) -> list[dict]:
    """The results of scenes that are training scenes now: train role, not excluded."""
    return [
        r
        for r in results
        if tag.get(r["scene"], (None, None))[1] == "train" and r["scene"] not in excluded
    ]


if __name__ == "__main__":
    sys.exit(main())
