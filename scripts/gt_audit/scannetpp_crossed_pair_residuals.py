"""Per-pair label precision of the ScanNet++ crossed cell.

Question: for each iPhone-vs-DSLR training pair, how far is the depth + pose label
from an independent image match? The labels inherit the absolute disagreement of
two reconstructions (COLMAP DSLR vs the iPhone track),
so this measures it pair by pair and the dataset gates on it
(``crossed_pair_gate`` in configs/scannetpp_eval_scenes.json).

Per pair:
  1. SIFT (OpenCV defaults) at native resolution: the cached iPhone frame (960 x 720)
     and the DSLR image (1752 x 1168), grayscale; brute-force L2 2-NN, Lowe ratio 0.8.
  2. ``cv2.findFundamentalMat`` USAC_MAGSAC, 1 px, confidence 0.999999,
     ``MAX_ITERS`` iterations. The epipolar fit uses only the images, never the pose.
  3. Each inlier's iPhone keypoint is mapped to the 560 training grid with the
     pixel-centre-correct u = (x_cv + 0.5) * 560 / W_native (OpenCV puts pixel
     centres on integers, romatch on i + 0.5), normalised 2u/560 - 1, and warped by
     romatch ``warp_kpts`` on the SAME 560 depths, K and T the training sample carries
     (``ScanNetPPCrossed.label_geometry`` with ``depth_resize="nearest-exact"``,
     nothing re-derived here). Only keypoints with a valid label are kept.
  4. Residual = the ANGLE between the two DSLR (view B) rays through the label point
     and through the SIFT match point, both unprojected with K2 at the 560 grid where
     both points live. FOV-correct for the 124 deg DSLR pinhole, and the physical
     quantity D2 modelled (0.297 deg <-> 2.56 iPhone px). Also recorded: the median
     B-grid 560 px distance (what the loss penalises) and the signed mean label minus
     match per axis in B-grid 560 px (about 0 over all pairs, else a convention bug).

Depth sampling. D5 names ``depth_interpolation_mode="nearest-exact"``, but romatch
hands that string to ``F.grid_sample``, which accepts only bilinear / nearest /
bicubic and raises on "nearest-exact" (torch 2.5.1). The gate statistic therefore
uses grid_sample's ``nearest``, the mode with the same intent (the depth of exactly
one 560 pixel, no fg/bg mixing). The loss itself reads its 560 pixel centres with
``bilinear``, so every pair also carries the bilinear statistic as a diagnostic
(``med_deg_bilinear``, ``n_valid_label_inliers_bilinear`` in residuals.csv).

Outputs:
  data/scannetpp/_train_cache/<scene>/crossed/label_agreement.csv   (what the dataset reads)
  runs/gt_audit/scannetpp_crossed_pairs/scenes/<scene>.csv          (+ bilinear diagnostic)
  runs/gt_audit/scannetpp_crossed_pairs/residuals.csv               (all pairs, scene column)
  runs/gt_audit/scannetpp_crossed_pairs/summary.json                (distribution, D2 tables)
  runs/gt_audit/scannetpp_crossed_pairs/commands.txt

Every csv row carries ``index_sha256`` (sha256 of the index.npz measured) and
``depth_resize`` (of the labels); the dataset raises when either disagrees with
the cache it loads.

Deterministic (OpenCV SIFT, BFMatcher and USAC with its fixed seed; one thread per
worker) and resumable per scene: a scene is skipped when both csvs exist AND the
cache csv was measured on the current index.npz under this depth resize; a
rebuilt cache is redone without --force. A process pool runs over scenes. CPU only.

  CUDA_VISIBLE_DEVICES=-1 .venv/Scripts/python.exe scripts/gt_audit/scannetpp_crossed_pair_residuals.py
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

if not os.environ.get("CUDA_VISIBLE_DEVICES"):  # Windows drops empty env vars; -1 hides every GPU
    os.environ["CUDA_VISIBLE_DEVICES"] = "-1"

import cv2
import numpy as np
import torch
from romatch.utils.utils import warp_kpts

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "scripts" / "training"))
sys.path.insert(0, str(REPO / "src"))
from scannetpp_crossed_dataset import (  # noqa: E402
    CACHE_DIR,
    LABEL_AGREEMENT,
    PROVENANCE,
    ScanNetPPCrossed,
    gate_keeps,
    index_sha256,
)

R = 560
RATIO = 0.8
MAGSAC_PX = 1.0
MAGSAC_CONF = 0.999999
MAX_ITERS = 10000
DEPTH_RESIZE = "nearest-exact"
SAMPLE_MODE = "nearest"  # grid_sample has no "nearest-exact"; see the module docstring
DIAG_MODE = "bilinear"  # what the loss reads at its pixel centres
IPHONE_PX_PER_RAD = 559.0  # D1: centre-of-image iPhone px equivalent = deg * pi/180 * 559
COLUMNS = [
    "iphone_name",
    "dslr_name",
    "n_matches",
    "n_inliers",
    "n_valid_label_inliers",
    "med_deg",
    "p90_deg",
    "med_px_b560",
    "signed_mean_dx_b560",
    "signed_mean_dy_b560",
]
DIAG_COLUMNS = ["med_deg_bilinear", "n_valid_label_inliers_bilinear"]
DEG_THRESHOLDS = (0.20, 0.25, 0.30, 0.40)
PX_THRESHOLDS = (2.0, 2.5, 3.0, 4.0)
INLIER_MINIMA = (10, 15, 20, 30)
GATE_DEG, GATE_MIN_INL = 0.30, 15  # D2, D3
ESCAPE_FRAC = 0.40  # D2: below this kept share the gate is not applied
SPARSE_SCENE = 10


def sift_inliers(gray_a: np.ndarray, gray_b: np.ndarray):
    """(pts_a, pts_b) of the USAC_MAGSAC inliers in native OpenCV pixel coordinates,
    plus n_matches (after the ratio test) and n_inliers."""
    sift = cv2.SIFT_create()
    ka, da = sift.detectAndCompute(gray_a, None)
    kb, db = sift.detectAndCompute(gray_b, None)
    empty = np.zeros((0, 2), np.float64)
    if da is None or db is None or len(ka) < 2 or len(kb) < 2:
        return empty, empty, 0, 0
    knn = cv2.BFMatcher(cv2.NORM_L2).knnMatch(da, db, k=2)
    good = [m[0] for m in knn if len(m) == 2 and m[0].distance < RATIO * m[1].distance]
    if len(good) < 8:
        return empty, empty, len(good), 0
    pa = np.array([ka[m.queryIdx].pt for m in good], np.float64)
    pb = np.array([kb[m.trainIdx].pt for m in good], np.float64)
    _, mask = cv2.findFundamentalMat(pa, pb, cv2.USAC_MAGSAC, MAGSAC_PX, MAGSAC_CONF, MAX_ITERS)
    if mask is None:
        return empty, empty, len(good), 0
    inl = mask.ravel().astype(bool)
    return pa[inl], pb[inl], len(good), int(inl.sum())


def to_grid(pts: np.ndarray, w_native: int, h_native: int) -> np.ndarray:
    """OpenCV pixel coords (centres on integers) -> continuous 560 grid coords
    (romatch: pixel i spans [i, i + 1], centre i + 0.5)."""
    out = np.empty_like(pts, dtype=np.float64)
    out[:, 0] = (pts[:, 0] + 0.5) * R / w_native
    out[:, 1] = (pts[:, 1] + 0.5) * R / h_native
    return out


def label_points(geom: dict, ua: np.ndarray, mode: str):
    """warp_kpts on the sample's own 560 tensors: (valid (L,), label xy in B 560 px (L, 2))."""
    kn = torch.from_numpy(2.0 * ua / R - 1.0)[None].double()
    valid, w = warp_kpts(
        kn,
        geom["d_a"][None].double(),
        geom["d_b"][None].double(),
        geom["T_1to2"][None].double(),
        geom["K1"][None].double(),
        geom["K2"][None].double(),
        depth_interpolation_mode=mode,
    )
    hb, wb = geom["d_b"].shape
    xy = torch.stack(((w[0, :, 0] + 1) * wb / 2, (w[0, :, 1] + 1) * hb / 2), -1)
    return valid[0].bool().numpy(), xy.numpy()


def ray_angles_deg(k2: np.ndarray, p: np.ndarray, q: np.ndarray) -> np.ndarray:
    """Angle (deg) between the rays K2^-1 [p, 1] and K2^-1 [q, 1], per row."""
    kinv = np.linalg.inv(k2)
    one = np.ones((len(p), 1))
    rp = np.hstack([p, one]) @ kinv.T
    rq = np.hstack([q, one]) @ kinv.T
    cross = np.linalg.norm(np.cross(rp, rq), axis=1)
    return np.degrees(np.arctan2(cross, np.einsum("ij,ij->i", rp, rq)))


def residual_stats(geom, pa, pb, size_a, size_b, mode):
    """(n_valid_label, stats or None) for matched native OpenCV points pa (iPhone
    image, size_a = (W, H)) and pb (DSLR image, size_b)."""
    ua = to_grid(pa, *size_a)
    ub = to_grid(pb, *size_b)
    valid, lab = label_points(geom, ua, mode)
    if not valid.any():
        return 0, None
    lab, sm = lab[valid], ub[valid]
    deg = ray_angles_deg(geom["K2"].double().numpy(), lab, sm)
    d = lab - sm
    return int(valid.sum()), {
        "med_deg": float(np.median(deg)),
        "p90_deg": float(np.percentile(deg, 90)),
        "med_px_b560": float(np.median(np.linalg.norm(d, axis=1))),
        "signed_mean_dx_b560": float(d[:, 0].mean()),
        "signed_mean_dy_b560": float(d[:, 1].mean()),
    }


def pair_residual(ds: ScanNetPPCrossed, n: int) -> dict:
    geom = ds.label_geometry(n)
    it = geom["item"]
    gray_a = cv2.imread(str(ds._data_root / it["ip_image"]), cv2.IMREAD_GRAYSCALE)
    gray_b = cv2.imread(str(ds._data_root / it["dslr_image"]), cv2.IMREAD_GRAYSCALE)
    if gray_a is None or gray_b is None:
        raise FileNotFoundError(f"cannot read {it['ip_image']} or {it['dslr_image']}")
    pa, pb, n_matches, n_inl = sift_inliers(gray_a, gray_b)
    row = {
        "iphone_name": Path(it["depth"]).stem,
        "dslr_name": Path(it["depth_b"]).stem,
        "n_matches": n_matches,
        "n_inliers": n_inl,
        "n_valid_label_inliers": 0,
        "med_deg": math.nan,
        "p90_deg": math.nan,
        "med_px_b560": math.nan,
        "signed_mean_dx_b560": math.nan,
        "signed_mean_dy_b560": math.nan,
        "med_deg_bilinear": math.nan,
        "n_valid_label_inliers_bilinear": 0,
    }
    if n_inl == 0:
        return row
    size_a, size_b = gray_a.shape[::-1], gray_b.shape[::-1]
    nv, st = residual_stats(geom, pa, pb, size_a, size_b, SAMPLE_MODE)
    row["n_valid_label_inliers"] = nv
    if st is not None:
        row.update(st)
    nv_b, st_b = residual_stats(geom, pa, pb, size_a, size_b, DIAG_MODE)
    row["n_valid_label_inliers_bilinear"] = nv_b
    if st_b is not None:
        row["med_deg_bilinear"] = st_b["med_deg"]
    return row


def scene_rows(root: Path, sid: str, config_path: Path | None = None) -> list[dict]:
    """Every crossed pair of one scene, in index order, through the dataset's own
    label geometry (ungated, no paste, nearest-exact depth resize)."""
    cv2.setRNGSeed(0)
    sha = index_sha256(Path(root) / CACHE_DIR / sid / "crossed" / "index.npz")
    ds = ScanNetPPCrossed(
        Path(root),
        scenes=[sid],
        config_path=config_path,
        ht=R,
        wt=R,
        paste_p=0.0,
        depth_resize=DEPTH_RESIZE,
        gate=None,
    )
    z = np.load(Path(root) / CACHE_DIR / sid / "crossed" / "index.npz", allow_pickle=False)
    keys = [(str(a), str(b)) for a, b in zip(z["iphone_name"], z["dslr_name"], strict=True)]
    rows = [pair_residual(ds, n) for n in range(len(ds))]
    got = [(r["iphone_name"], r["dslr_name"]) for r in rows]
    if got != keys:
        raise RuntimeError(f"{sid}: dataset items do not follow the index order")
    for r in rows:
        r["index_sha256"], r["depth_resize"] = sha, DEPTH_RESIZE
    return rows


def csv_is_current(path: Path, index: Path) -> bool:
    """True iff every row of a residual csv names this index.npz and DEPTH_RESIZE."""
    if not path.is_file():
        return False
    with path.open(newline="", encoding="utf-8") as fh:
        rd = csv.DictReader(fh)
        if any(c not in (rd.fieldnames or []) for c in PROVENANCE):
            return False
        prov = {(r["index_sha256"], r["depth_resize"]) for r in rd}
    return prov == {(index_sha256(index), DEPTH_RESIZE)}


def _fmt(v) -> str:
    if isinstance(v, float):
        return "" if math.isnan(v) else f"{v:.8g}"
    return str(v)


def _write_csv(path: Path, rows: list[dict], cols: list[str]) -> None:
    tmp = path.with_suffix(".csv.tmp")
    with tmp.open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(cols)
        for r in rows:
            w.writerow([_fmt(r[c]) for c in cols])
    os.replace(tmp, path)


def run_scene(root: str, sid: str, out_dir: str, config_path: str | None, force: bool):
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    cache_csv = Path(root) / CACHE_DIR / sid / "crossed" / LABEL_AGREEMENT
    run_csv = Path(out_dir) / "scenes" / f"{sid}.csv"
    index = cache_csv.parent / "index.npz"
    if not force and csv_is_current(run_csv, index) and csv_is_current(cache_csv, index):
        return sid, None, 0.0
    t0 = time.time()
    rows = scene_rows(Path(root), sid, Path(config_path) if config_path else None)
    _write_csv(run_csv, rows, COLUMNS + DIAG_COLUMNS + list(PROVENANCE))
    _write_csv(cache_csv, rows, COLUMNS + list(PROVENANCE))
    return sid, len(rows), time.time() - t0


# ---------------- aggregation ----------------
def _read_scene(path: Path, sid: str) -> list[dict]:
    out = []
    with path.open(newline="", encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            d = {"scene": sid}
            for c in COLUMNS + DIAG_COLUMNS:
                v = r[c]
                if c in ("iphone_name", "dslr_name"):
                    d[c] = v
                elif c.startswith("n_"):
                    d[c] = int(v)
                else:
                    d[c] = float(v) if v != "" else math.nan
            out.append(d)
    return out


def _q(a, p):
    a = np.asarray([x for x in a if not math.isnan(x)], float)
    return float(np.percentile(a, p)) if a.size else None


def _kept_table(rows, scenes, key, thr, min_inl):
    per = {s: 0 for s in scenes}
    for r in rows:
        if r["n_valid_label_inliers"] >= min_inl and r[key] <= thr:
            per[r["scene"]] += 1
    tot = sum(per.values())
    return {
        "threshold": thr,
        "min_valid_inliers": min_inl,
        "kept": tot,
        "kept_frac": tot / len(rows),
        "scenes_below_10": sorted(s for s, k in per.items() if k < SPARSE_SCENE),
        "per_scene": per,
    }


def summarize(rows: list[dict], scenes: list[str], val_scenes: list[str]) -> dict:
    n = len(rows)
    ver = [r for r in rows if r["n_valid_label_inliers"] >= GATE_MIN_INL]
    any_valid = [r for r in rows if r["n_valid_label_inliers"] > 0]
    px_per_deg = math.pi / 180 * IPHONE_PX_PER_RAD
    five_px_deg = 5.0 / px_per_deg

    def dist(sub, key):
        vals = [r[key] for r in sub]
        return {
            "n": len(sub),
            "median": _q(vals, 50),
            "p10": _q(vals, 10),
            "p25": _q(vals, 25),
            "p75": _q(vals, 75),
            "p90": _q(vals, 90),
            "mean": float(np.nanmean(vals)) if vals else None,
        }

    def deg_block(sub):
        d = dist(sub, "med_deg")
        d["median_iphone_px_centre"] = d["median"] * px_per_deg if d["median"] is not None else None
        d["p90_iphone_px_centre"] = d["p90"] * px_per_deg if d["p90"] is not None else None
        d["share_above_5_iphone_px_centre"] = (
            sum(r["med_deg"] > five_px_deg for r in sub) / len(sub) if sub else None
        )
        return d

    def signed(sub):
        if not sub:
            return None
        w = sum(r["n_valid_label_inliers"] for r in sub)
        out = {"n_pairs": len(sub)}
        for ax in ("dx", "dy"):
            v = [r[f"signed_mean_{ax}_b560"] for r in sub]
            out[f"pair_mean_{ax}"] = float(np.mean(v))
            out[f"pair_median_{ax}"] = float(np.median(v))
            out[f"inlier_weighted_{ax}"] = (
                sum(r[f"signed_mean_{ax}_b560"] * r["n_valid_label_inliers"] for r in sub) / w
            )
        return out

    deg_tables = [_kept_table(rows, scenes, "med_deg", t, GATE_MIN_INL) for t in DEG_THRESHOLDS]
    px_tables = [_kept_table(rows, scenes, "med_px_b560", t, GATE_MIN_INL) for t in PX_THRESHOLDS]
    inl_tables = [
        dict(
            _kept_table(rows, scenes, "med_deg", GATE_DEG, m),
            unverifiable=sum(r["n_valid_label_inliers"] < m for r in rows),
        )
        for m in INLIER_MINIMA
    ]
    gate = {"max_median_deg": GATE_DEG, "min_valid_inliers": GATE_MIN_INL}
    kept = [r for r in rows if gate_keeps(r["med_deg"], r["n_valid_label_inliers"], gate)]
    kept_frac = len(kept) / n
    both = [r for r in rows if r["n_valid_label_inliers"] >= GATE_MIN_INL]
    flips = sum(
        gate_keeps(r["med_deg"], r["n_valid_label_inliers"], gate)
        != gate_keeps(r["med_deg_bilinear"], r["n_valid_label_inliers_bilinear"], gate)
        for r in rows
    )
    per_scene_med = {s: _q([r["med_deg"] for r in ver if r["scene"] == s], 50) for s in scenes}
    return {
        "n_pairs": n,
        "n_scenes": len(scenes),
        "params": {
            "sift": "cv2.SIFT_create() defaults, native resolution, grayscale",
            "ratio": RATIO,
            "estimator": "cv2.findFundamentalMat USAC_MAGSAC",
            "magsac_px": MAGSAC_PX,
            "confidence": MAGSAC_CONF,
            "max_iters": MAX_ITERS,
            "keypoint_to_grid": "u = (x_cv + 0.5) * 560 / W_native, normalised 2u/560 - 1",
            "depth_resize": DEPTH_RESIZE,
            "warp_kpts_depth_sampling": SAMPLE_MODE,
            "diagnostic_depth_sampling": DIAG_MODE,
            "residual": "angle between K2^-1[label,1] and K2^-1[sift,1] at the 560 grid (deg)",
            "iphone_px_equivalent": "deg * pi/180 * 559 (exact only at the image centre)",
        },
        "counts": {
            "no_inliers": sum(r["n_inliers"] == 0 for r in rows),
            "no_valid_label_inlier": n - len(any_valid),
            "below_15_valid_inliers": n - len(ver),
        },
        "distribution_verifiable_ge15": {
            "med_deg": deg_block(ver),
            "med_px_b560": dist(ver, "med_px_b560"),
            "p90_deg_within_pair": dist(ver, "p90_deg"),
        },
        "distribution_any_valid": {"med_deg": deg_block(any_valid)},
        "d2_reference": {
            "median_iphone_px": 2.56,
            "p90_iphone_px": 7.4,
            "h_population_fit_p90_range": [7.375, 7.497],
            "h_population_fit_share_above_5px_range": [0.177, 0.195],
            "pose_angle_deg": 0.297,
        },
        "signed_mean_b560": {
            "all_pairs_with_a_valid_inlier": signed(any_valid),
            "verifiable_ge15": signed(ver),
            "kept_at_0p30deg": signed(kept),
        },
        "threshold_tables_deg_min15": deg_tables,
        "threshold_tables_b560px_min15": px_tables,
        "inlier_minima_at_0p30deg": inl_tables,
        "decision": {
            "rule": "median angular residual <= 0.30 deg and >= 15 valid-label inliers",
            "kept": len(kept),
            "kept_frac": kept_frac,
            "escape_hatch_frac": ESCAPE_FRAC,
            "applied": kept_frac >= ESCAPE_FRAC,
            "val_scenes": {
                s: [
                    sum(1 for r in kept if r["scene"] == s),
                    sum(1 for r in rows if r["scene"] == s),
                ]
                for s in val_scenes
            },
        },
        "nearest_vs_bilinear": {
            "pairs_ge15_both": len(both),
            "median_abs_diff_deg": _q(
                [abs(r["med_deg"] - r["med_deg_bilinear"]) for r in both], 50
            ),
            "p99_abs_diff_deg": _q([abs(r["med_deg"] - r["med_deg_bilinear"]) for r in both], 99),
            "gate_decision_flips": flips,
        },
        "per_scene_median_deg": per_scene_med,
    }


def main(argv: list[str] | None = None) -> int:
    from gconbench.utils.paths import data_root, runs_root

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--scenes", default="", help="comma list; default every cached crossed scene")
    ap.add_argument("--force", action="store_true", help="recompute scenes that already have csvs")
    ap.add_argument("--no-summary", action="store_true")
    args = ap.parse_args(argv)

    cfg_path = REPO / "configs" / "scannetpp_eval_scenes.json"
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    root = data_root() / "scannetpp"
    excluded = set(cfg.get("crossed_exclude", []))
    pool = [s for s in args.scenes.split(",") if s] or list(cfg["train"])
    scenes = [
        s
        for s in pool
        if s not in excluded and (root / CACHE_DIR / s / "crossed" / "index.npz").is_file()
    ]
    out_dir = runs_root() / "gt_audit" / "scannetpp_crossed_pairs"
    (out_dir / "scenes").mkdir(parents=True, exist_ok=True)
    cmd = " ".join([Path(sys.executable).name, *sys.argv])
    with (out_dir / "commands.txt").open("a", encoding="utf-8") as fh:
        fh.write(
            f"{time.strftime('%Y-%m-%d %H:%M:%S')}  CUDA_VISIBLE_DEVICES="
            f"{os.environ.get('CUDA_VISIBLE_DEVICES')}  {cmd}\n"
        )
    print(f"{len(scenes)} scenes, {args.workers} workers -> {out_dir}", flush=True)

    t0 = time.time()
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        futs = [
            ex.submit(run_scene, str(root), s, str(out_dir), str(cfg_path), args.force)
            for s in scenes
        ]
        for i, f in enumerate(as_completed(futs), 1):
            sid, n, dt = f.result()
            state = "cached" if n is None else f"{n} pairs in {dt:.0f} s"
            print(f"[{i}/{len(scenes)}] {sid}: {state}  ({time.time() - t0:.0f} s)", flush=True)

    if args.no_summary:
        return 0
    rows: list[dict] = []
    for s in scenes:
        rows += _read_scene(out_dir / "scenes" / f"{s}.csv", s)
    _write_csv(out_dir / "residuals.csv", rows, ["scene", *COLUMNS, *DIAG_COLUMNS])
    val_scenes = list(cfg["train"])[-5:]  # the trainers' SPP_VAL = 5 held-out scenes
    summary = summarize(rows, scenes, val_scenes)
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    d = summary["distribution_verifiable_ge15"]["med_deg"]
    dec = summary["decision"]
    print(
        f"pairs {summary['n_pairs']}  verifiable {d['n']}  median {d['median']:.3f} deg "
        f"({d['median_iphone_px_centre']:.2f} iPhone px at centre)  p90 {d['p90']:.3f} deg  "
        f">5 px {d['share_above_5_iphone_px_centre']:.3f}  kept@0.30 {dec['kept']} "
        f"({dec['kept_frac']:.3f}) applied={dec['applied']}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
