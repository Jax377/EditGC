"""Pose-vs-mesh screen of the ScanNet++ scenes the scorer trains on, CPU.

The camera-pair truth (gconbench.scorer.builder.camera) projects laser-mesh depth with
COLMAP poses; the two are registered separately. One held-out scene (0796447f4b) was
found 12 % off in scale by a SIFT end-point check (GT audit 2026-10-11: 4.0 px median
against 0.48 px on the DEV ladder), while the non-DEV training scenes were never
screened. This script screens them with two signals per pair:

* warp ZNCC: B sampled at the truth's landing points of A's visible cells (560 grid,
  nearest), against A, grey levels; and the same without the warp as a null. A wrong
  pose misaligns the overlay and drops it; a small scale error does not (the 12 %
  scene passed a ZNCC check), so this catches gross failures only.
* SIFT end-point error: SIFT on both native frames, ratio test 0.8, MAGSAC fundamental
  inliers (1 px); at each inlier keypoint of A the truth's landing in B (match_ab,
  bilinear between four visible cells, else skipped), and its distance in native B px
  to the SIFT match. Only pairs with at least ``MIN_USED`` usable inliers count: on
  wide baselines with fewer, MAGSAC accepts a wrong fundamental on repeated structure
  (tiles, chairs) and the error says nothing about the truth.

Per scene, ``--pairs`` pairs spread over the source's pair index (identity anchors
skipped); a scene is flagged when its median warp ZNCC is below ``ZNCC_MIN`` or the
median of its well-matched pairs' errors exceeds ``--gate-px`` with at least
``MIN_PAIRS`` such pairs.

Outputs (under the runs root): scorer/camera_qc/scannetpp_{split}_pairs.csv (one row
per pair) and scorer/camera_qc/scannetpp_{split}_scenes.json (per scene and the flags).

  python scripts/scorer_camera_qc.py --split train
  python scripts/scorer_camera_qc.py --split val
  python scripts/scorer_camera_qc.py --split dev   # calibration: the DEV ladder scenes, screened in the audit
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time

import cv2
import numpy as np

from gconbench.scorer.builder import get_source
from gconbench.scorer.grid import GRID
from gconbench.scorer.paths import runs_path

GATE_PX = 2.0
MIN_USED = 50
MIN_PAIRS = 3
ZNCC_MIN = 0.7


def _sift_inliers(a: np.ndarray, b: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    sift = cv2.SIFT_create(nfeatures=4000)
    ga = cv2.cvtColor(a, cv2.COLOR_RGB2GRAY)
    gb = cv2.cvtColor(b, cv2.COLOR_RGB2GRAY)
    ka, da = sift.detectAndCompute(ga, None)
    kb, db = sift.detectAndCompute(gb, None)
    if da is None or db is None or len(ka) < 8 or len(kb) < 8:
        return np.zeros((0, 2)), np.zeros((0, 2))
    knn = cv2.BFMatcher().knnMatch(da, db, k=2)
    good = [m for m, n in (p for p in knn if len(p) == 2) if m.distance < 0.8 * n.distance]
    if len(good) < 8:
        return np.zeros((0, 2)), np.zeros((0, 2))
    pa = np.float64([ka[m.queryIdx].pt for m in good])
    pb = np.float64([kb[m.trainIdx].pt for m in good])
    _, mask = cv2.findFundamentalMat(pa, pb, cv2.USAC_MAGSAC, 1.0, 0.999, 10000)
    if mask is None:
        return np.zeros((0, 2)), np.zeros((0, 2))
    keep = mask.ravel().astype(bool)
    return pa[keep], pb[keep]


def landing_at(match: np.ndarray, pts_px: np.ndarray, w: int, h: int) -> np.ndarray:
    """Bilinear sample of a (g, g, 2) normalized landing field at native pixel points of a
    w x h frame (OpenCV coordinates: pixel centres at integers); NaN where any of the
    four cells has no landing."""
    g = match.shape[0]
    # OpenCV point (x, y) -> RoMa coordinate x + 0.5 -> grid index units
    gx = (pts_px[:, 0] + 0.5) / w * g - 0.5
    gy = (pts_px[:, 1] + 0.5) / h * g - 0.5
    x0 = np.clip(np.floor(gx).astype(np.int64), 0, g - 2)
    y0 = np.clip(np.floor(gy).astype(np.int64), 0, g - 2)
    tx = (gx - x0)[:, None]
    ty = (gy - y0)[:, None]
    f00, f01 = match[y0, x0], match[y0, x0 + 1]
    f10, f11 = match[y0 + 1, x0], match[y0 + 1, x0 + 1]
    return (f00 * (1 - tx) + f01 * tx) * (1 - ty) + (f10 * (1 - tx) + f11 * tx) * ty


def _zncc(x: np.ndarray, y: np.ndarray) -> float:
    if len(x) < 100:
        return float("nan")
    x, y = x - x.mean(), y - y.mean()
    return float((x * y).mean() / (x.std() * y.std() + 1e-9))


def warp_zncc(a: np.ndarray, b: np.ndarray, match: np.ndarray) -> tuple[float, float]:
    """(ZNCC of A against B warped through the truth, ZNCC against B unwarped) over A's
    visible cells, grey levels on the grid's squash of both images."""
    from PIL import Image

    def grey(x):
        return np.asarray(Image.fromarray(x).resize((GRID, GRID), Image.BILINEAR), np.float64).mean(
            -1
        )

    ga, gb = grey(a), grey(b)
    vis = np.isfinite(match).all(axis=-1)
    u = np.clip(np.round((match[..., 0] + 1) / 2 * GRID - 0.5), 0, GRID - 1)
    v = np.clip(np.round((match[..., 1] + 1) / 2 * GRID - 0.5), 0, GRID - 1)
    ui = np.nan_to_num(u).astype(np.int64)
    vi = np.nan_to_num(v).astype(np.int64)
    return _zncc(ga[vis], gb[vi[vis], ui[vis]]), _zncc(ga[vis], gb[vis])


def screen_pair(src, item: str) -> dict:
    base = src.load(item)
    a, b = base.image_a, base.image_b
    z, z0 = warp_zncc(a, b, base.truth.match_ab)
    pa, pb = _sift_inliers(a, b)
    out = {"item": item, "scene": src.scene_of(item), "zncc": z, "zncc_unwarped": z0}
    out["n_inliers"] = len(pa)
    if len(pa) == 0:
        return {**out, "n_used": 0, "epe_median": float("nan"), "epe_p90": float("nan")}
    hb, wb = b.shape[:2]
    lab = landing_at(base.truth.match_ab, pa, a.shape[1], a.shape[0])
    ok = np.isfinite(lab).all(axis=1)
    gt_px = np.stack([(lab[ok, 0] + 1) / 2 * wb - 0.5, (lab[ok, 1] + 1) / 2 * hb - 0.5], axis=1)
    epe = np.linalg.norm(gt_px - pb[ok], axis=1)
    return {
        **out,
        "n_used": int(ok.sum()),
        "epe_median": float(np.median(epe)) if len(epe) else float("nan"),
        "epe_p90": float(np.quantile(epe, 0.9)) if len(epe) else float("nan"),
    }


def scene_verdict(rows: list[dict], gate_px: float = GATE_PX) -> dict:
    """Per-scene summary of its pair rows and the flags."""
    good = [r["epe_median"] for r in rows if r["n_used"] >= MIN_USED]
    zs = [r["zncc"] for r in rows if np.isfinite(r["zncc"])]
    epe = float(np.median(good)) if good else float("nan")
    zncc = float(np.median(zs)) if zs else float("nan")
    flags = []
    if zs and zncc < ZNCC_MIN:
        flags.append("zncc")
    if len(good) >= MIN_PAIRS and epe > gate_px:
        flags.append("epe")
    return {
        "pairs": len(rows),
        "well_matched": len(good),
        "median_epe_px": epe,
        "median_zncc": zncc,
        "median_zncc_unwarped": float(np.nanmedian([r["zncc_unwarped"] for r in rows])),
        "flags": flags,
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--split", default="train", choices=("train", "val", "dev"))
    ap.add_argument("--pairs", type=int, default=16, help="pairs per scene")
    ap.add_argument("--gate-px", type=float, default=GATE_PX)
    ap.add_argument("--out", default="scorer/camera_qc")
    a = ap.parse_args(argv)
    src = get_source("scannetpp")(split=a.split)
    out = runs_path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    by_scene: dict[str, list[str]] = {}
    for it in src.items():
        _, fa, fb = src.frames_of(it)
        if fa != fb:  # an identity anchor is exact by construction and says nothing
            by_scene.setdefault(src.scene_of(it), []).append(it)
    rows, scenes = [], {}
    t0 = time.time()
    for s in sorted(by_scene):
        items = by_scene[s]
        pick = [items[int(i)] for i in np.linspace(0, len(items) - 1, a.pairs).round()]
        rs = [screen_pair(src, it) for it in dict.fromkeys(pick)]
        rows += rs
        scenes[s] = scene_verdict(rs, a.gate_px)
        print(f"{s}: {scenes[s]} ({time.time() - t0:.0f} s)", flush=True)
    tag = f"scannetpp_{a.split}"
    with (out / f"{tag}_pairs.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    good = [r["epe_median"] for r in rows if r["n_used"] >= MIN_USED]
    summary = {
        "gate_px": a.gate_px,
        "min_used": MIN_USED,
        "min_pairs": MIN_PAIRS,
        "zncc_min": ZNCC_MIN,
        "pairs": len(rows),
        "well_matched_pairs": len(good),
        "well_matched_epe_median_px": float(np.median(good)) if good else float("nan"),
        "scene_epe_quartiles_px": [
            float(q)
            for q in np.nanquantile(
                [v["median_epe_px"] for v in scenes.values()], [0.25, 0.5, 0.75]
            )
        ],
        "zncc_median": float(np.nanmedian([r["zncc"] for r in rows])),
        "zncc_unwarped_median": float(np.nanmedian([r["zncc_unwarped"] for r in rows])),
        "flagged": {s: v["flags"] for s, v in scenes.items() if v["flags"]},
        "scenes": scenes,
    }
    (out / f"{tag}_scenes.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    print(json.dumps({k: v for k, v in summary.items() if k != "scenes"}), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
