"""Fit and validate the camera drift of the multilum train scenes excluded for it.

The audit of 2026-10-11 (item G5) excluded five multilum train scenes whose camera
moves 2 to 4 native px across the 25 illuminations: the zero-motion label is wrong
there. This tool measures the drift, checks that it is a single global motion, and
writes configs/multilum_drift.json; the training cells (scripts/training/
multilum_drift.py, extra_cells.py) relabel a scene only when its fit validates.

Measurement (the 2026-10-11 estimator, area methods such as phase correlation and
ECC are unreliable under relighting): SIFT (4000 features) on the native gray
dir_*_mip2.jpg frames, mutual nearest neighbours passing Lowe's ratio 0.75, then a
translation RANSAC (one-match hypotheses, inliers within 1.5 px, refit = mean of the
inliers, three refinement rounds). Every unordered pair (a, b) of a scene's
illuminations gives d_ab = where a's content sits in b minus where it sits in a. A
pair is reliable with >= 30 inliers, inliers >= 50 % of the matches and inliers in
>= 4 of 16 tiles (the audit's rule).

Fit: one offset p_k per illumination, least squares over the reliable pairs
(d_ab = p_b - p_a), gauge p = 0 at the first illumination of the fit. An
illumination enters the fit with >= 3 reliable pairs to other entered
illuminations (iterated) and inside the reference's connected component; the
rest get no offset and are not trained on.

Validation, fixed before any real scene was fitted (2026-10-15):
  V1 held-out agreement. Five folds of the reliable pairs (seed 0): each fold is
     predicted by the fit on the other four; |d_ab - (p_b - p_a)| over all held-out
     pairs must have p95 <= 0.35 native px and max <= 0.75 native px. (At 560 the
     frames shrink 1500 x 1000 -> 560 x 560: 0.35 px is 0.13 px in x, 0.20 px in y.)
  V2 one motion. For every reliable pair a second RANSAC on the matches outside the
     first mode: a pair is two-mode when that mode holds >= max(15, 0.2 x first-mode
     inliers) matches and lies >= 1 px from the first. At most 2 % of the reliable
     pairs may be two-mode (local scene motion or a non-translational camera motion
     shows up here).
  V3 coverage. At least 10 illuminations get an offset.
Verdict "relabel" when V1, V2 and V3 hold, else "exclude" (the scene stays out).
OVERRIDES, decided after the rule ran and kept in the config next to the rule's verdict:
  kingston_storage8: rule verdict relabel (two-mode pairs
  1.3 %, under the 2 % bar), but the pairs across its step at illumination 12 carry a
  static second mode (dir_3 -> dir_16: 716 matches move by (-0.97, 1.56) px, 155 spread
  over the frame stay at (0.11, 0.03)), the relit homography items gain nothing from the
  drift (ZNCC along the label 0.723 -> 0.723, 3 of 10 better; elm_basebath3 and
  willow_atrium3 gain in 11/11 and 9/9) and the 2026-10-11 audit saw local motion.
  Excluded: a global shift would mislabel the static region by about 1.8 px.
The same measurement on CALIBRATION scenes (train scenes not excluded, drawn by a
seeded sha256 rank) is reported next to it as the noise floor; it decides nothing.

Run (CPU, repo root):
  .venv/Scripts/python.exe scripts/gt_audit/multilum_drift_fit.py
Outputs: configs/multilum_drift.json (the label file the trainers read and hash) and
runs/gt_audit/multilum_drift/{pairs.csv, summary.json}.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from datetime import date
from pathlib import Path

import cv2
import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "scripts" / "training"))
sys.path.insert(0, str(REPO / "src"))

cv2.setNumThreads(1)

N_FEATURES = 4000
RATIO = 0.75
RANSAC_THR = 1.5
RANSAC_ITERS = 600
REL_MIN_INLIERS, REL_MIN_FRAC, REL_MIN_TILES, GRID = 30, 0.5, 4, 4
MIN_PAIRS_PER_ILLUM = 3
MIN_ILLUMS = 10
CV_FOLDS = 5
CV_P95_MAX = 0.35
CV_MAX_MAX = 0.75
TWO_MODE_MIN, TWO_MODE_REL, TWO_MODE_SEP = 15, 0.2, 1.0
TWO_MODE_MAX = 0.02
G5_MARK = "audit item G5"  # the exclusion reasons this tool replaces
OVERRIDES = {  # scene -> why the rule's "relabel" is overruled (see the docstring)
    "kingston_storage8": "exclude despite the rule: a static second mode (about 14 % of the "
    "matches across the step at illumination 12 stay at 0 px while the rest move 1.8 px) and "
    "no registration gain on relit homography items; the 2026-10-11 audit saw local motion",
}
N_CALIBRATION = 5

_SIFT = None


def features(gray: np.ndarray):
    """(keypoint xy (N, 2), descriptors) of a gray float or uint8 frame."""
    global _SIFT
    if _SIFT is None:
        _SIFT = cv2.SIFT_create(nfeatures=N_FEATURES)
    g8 = np.clip(gray, 0, 255).astype(np.uint8)
    kp, desc = _SIFT.detectAndCompute(g8, None)
    xy = np.array([k.pt for k in kp], dtype=np.float64).reshape(-1, 2)
    return xy, desc


def mutual_matches(fa, fb) -> tuple[np.ndarray, np.ndarray]:
    """Matched keypoint positions (pa, pb): mutual nearest neighbours passing the ratio test."""
    (xa, da), (xb, db) = fa, fb
    if da is None or db is None or len(xa) < 8 or len(xb) < 8:
        return np.zeros((0, 2)), np.zeros((0, 2))
    bf = cv2.BFMatcher(cv2.NORM_L2)
    m1 = bf.knnMatch(da, db, k=2)
    back = {m[0].queryIdx: m[0].trainIdx for m in bf.knnMatch(db, da, k=1) if m}
    good = [
        m[0]
        for m in m1
        if len(m) == 2
        and m[0].distance < RATIO * m[1].distance
        and back.get(m[0].trainIdx) == m[0].queryIdx
    ]
    ia = np.array([m.queryIdx for m in good], dtype=int)
    ib = np.array([m.trainIdx for m in good], dtype=int)
    return xa[ia], xb[ib]


def ransac_translation(d: np.ndarray, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """(translation, inlier mask) of displacement vectors d (N, 2): one-match hypotheses,
    inliers within RANSAC_THR, refit = mean of the inliers (three rounds)."""
    if len(d) == 0:
        return np.full(2, np.nan), np.zeros(0, bool)
    rng = np.random.default_rng(seed)
    best = None
    for i in rng.integers(0, len(d), size=min(RANSAC_ITERS, 3 * len(d))):
        inl = np.hypot(*(d - d[i]).T) < RANSAC_THR
        if best is None or inl.sum() > best.sum():
            best = inl
    t = d[best].mean(0)
    for _ in range(3):
        best = np.hypot(*(d - t).T) < RANSAC_THR
        t = d[best].mean(0)
    return t, best


def pair_measure(fa, fb, shape: tuple[int, int]) -> dict:
    """Translation of b relative to a, its support, and the second-mode check."""
    h, w = shape
    pa, pb = mutual_matches(fa, fb)
    out = dict(n_match=len(pa), dx=np.nan, dy=np.nan, n_inl=0, tiles=0, n2=0)
    out.update(dx2=np.nan, dy2=np.nan, sep2=np.nan)
    if len(pa) < 8:
        out.update(reliable=False, two_mode=False)
        return out
    d = pb - pa
    t, inl = ransac_translation(d)
    tx = np.minimum((pa[:, 0] / w * GRID).astype(int), GRID - 1)
    ty = np.minimum((pa[:, 1] / h * GRID).astype(int), GRID - 1)
    tiles = int((np.bincount((ty * GRID + tx)[inl], minlength=GRID * GRID) >= 2).sum())
    n_inl = int(inl.sum())
    out.update(dx=float(t[0]), dy=float(t[1]), n_inl=n_inl, tiles=tiles)
    out["reliable"] = bool(
        n_inl >= REL_MIN_INLIERS and n_inl >= REL_MIN_FRAC * len(pa) and tiles >= REL_MIN_TILES
    )
    rest = d[~inl]
    if len(rest) >= TWO_MODE_MIN:
        t2, inl2 = ransac_translation(rest, seed=1)
        out.update(n2=int(inl2.sum()), dx2=float(t2[0]), dy2=float(t2[1]))
        out["sep2"] = float(np.hypot(*(t2 - t)))
    out["two_mode"] = bool(
        out["n2"] >= max(TWO_MODE_MIN, TWO_MODE_REL * n_inl) and out["sep2"] >= TWO_MODE_SEP
    )
    return out


def _component(nodes: set[int], edges: list[tuple[int, int]], root: int) -> set[int]:
    adj = {n: set() for n in nodes}
    for a, b in edges:
        if a in nodes and b in nodes:
            adj[a].add(b)
            adj[b].add(a)
    seen, todo = {root}, [root]
    while todo:
        for m in adj[todo.pop()] - seen:
            seen.add(m)
            todo.append(m)
    return seen


def fit_nodes(n: int, pairs: dict) -> list[int]:
    """Illuminations with >= MIN_PAIRS_PER_ILLUM reliable pairs among each other, inside
    the component of the first such illumination."""
    edges = [k for k, m in pairs.items() if m["reliable"]]
    nodes = set(range(n))
    while True:
        deg = {
            k: sum(1 for a, b in edges if k in (a, b) and a in nodes and b in nodes) for k in nodes
        }
        keep = {k for k in nodes if deg[k] >= MIN_PAIRS_PER_ILLUM}
        if keep == nodes:
            break
        nodes = keep
    if not nodes:
        return []
    return sorted(_component(nodes, edges, min(nodes)))


def solve(nodes: list[int], edges: list[tuple[int, int]], pairs: dict) -> dict[int, np.ndarray]:
    """Least-squares offsets p_k (gauge p = 0 at nodes[0]) from d_ab = p_b - p_a."""
    idx = {k: i for i, k in enumerate(nodes[1:])}
    rows, rhs = [], []
    for a, b in edges:
        r = np.zeros(len(idx))
        if b in idx:
            r[idx[b]] += 1.0
        if a in idx:
            r[idx[a]] -= 1.0
        rows.append(r)
        rhs.append((pairs[a, b]["dx"], pairs[a, b]["dy"]))
    p = np.zeros((len(nodes), 2))
    if idx:
        sol, *_ = np.linalg.lstsq(np.array(rows), np.array(rhs), rcond=None)
        p[1:] = sol
    return {k: p[i] for i, k in enumerate(nodes)}


def cross_validate(nodes: list[int], pairs: dict) -> tuple[np.ndarray, int]:
    """Held-out residuals |d_ab - (p_b - p_a)| over CV_FOLDS folds of the reliable pairs
    between fitted illuminations; also how many held-out pairs could not be predicted
    (an endpoint outside the training folds' component)."""
    ns = set(nodes)
    edges = [k for k, m in pairs.items() if m["reliable"] and k[0] in ns and k[1] in ns]
    order = np.random.default_rng(0).permutation(len(edges))
    res, skipped = [], 0
    for f in range(CV_FOLDS):
        test = [edges[i] for i in order[f::CV_FOLDS]]
        train = [e for e in edges if e not in set(test)]
        comp = _component(ns, train, nodes[0])
        sub = sorted(comp)
        p = solve(sub, [e for e in train if e[0] in comp and e[1] in comp], pairs)
        for a, b in test:
            if a not in comp or b not in comp:
                skipped += 1
                continue
            pred = p[b] - p[a]
            res.append(float(np.hypot(pairs[a, b]["dx"] - pred[0], pairs[a, b]["dy"] - pred[1])))
    return np.array(res), skipped


def fit_scene(images: list[np.ndarray], names: list[str]) -> dict:
    """Offsets (native px, gauge 0 at the first fitted illumination), validation and
    verdict for one scene's gray frames, ordered as names."""
    feats = [features(g) for g in images]
    shape = images[0].shape[:2]
    n = len(images)
    pairs = {
        (a, b): pair_measure(feats[a], feats[b], shape) for a in range(n) for b in range(a + 1, n)
    }
    nodes = fit_nodes(n, pairs)
    rel = [k for k, m in pairs.items() if m["reliable"]]
    offsets: dict[str, list[float]] = {}
    if nodes:
        ns = set(nodes)
        p = solve(nodes, [e for e in rel if e[0] in ns and e[1] in ns], pairs)
        offsets = {names[k]: [float(p[k][0]), float(p[k][1])] for k in nodes}
    res, skipped = cross_validate(nodes, pairs) if len(nodes) >= 2 else (np.array([]), 0)
    n_rel = len(rel)
    two = sum(1 for k in rel if pairs[k]["two_mode"])
    v = dict(
        n_illums=n,
        n_fitted=len(nodes),
        n_pairs=len(pairs),
        n_reliable=n_rel,
        cv_n=int(res.size),
        cv_skipped=int(skipped),
        cv_median_px=float(np.median(res)) if res.size else None,
        cv_p95_px=float(np.quantile(res, 0.95)) if res.size else None,
        cv_max_px=float(res.max()) if res.size else None,
        two_mode_pairs=two,
        two_mode_frac=two / n_rel if n_rel else None,
        max_offset_px=max((float(np.hypot(*o)) for o in offsets.values()), default=0.0),
    )
    v["V1"] = bool(res.size and v["cv_p95_px"] <= CV_P95_MAX and v["cv_max_px"] <= CV_MAX_MAX)
    v["V2"] = bool(n_rel and v["two_mode_frac"] <= TWO_MODE_MAX)
    v["V3"] = bool(len(nodes) >= MIN_ILLUMS)
    verdict = "relabel" if v["V1"] and v["V2"] and v["V3"] else "exclude"
    rows = [dict(a=names[a], b=names[b], **m) for (a, b), m in pairs.items()]
    return dict(verdict=verdict, offsets_px=offsets, validation=v, pairs=rows)


def final_verdict(scene: str, rule_verdict: str) -> tuple[str, str | None]:
    """(verdict, override reason): the rule's verdict unless OVERRIDES excludes the scene."""
    if rule_verdict == "relabel" and scene in OVERRIDES:
        return "exclude", OVERRIDES[scene]
    return rule_verdict, None


def write_json(path: Path, obj) -> None:
    """JSON with LF line endings on every platform (the config is hashed into checkpoints)."""
    text = json.dumps(obj, indent=1, default=float) + "\n"
    Path(path).write_text(text, encoding="utf-8", newline="\n")


# ---------------- the real scenes ----------------
def _gray(path: Path) -> np.ndarray:
    im = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if im is None:
        raise FileNotFoundError(path)
    return im.astype(np.float32)


def g5_scenes(exclusions: Path) -> dict[str, str]:
    """{scene: exact exclusion reason} of the multilum scenes the G5 audit excluded."""
    data = json.loads(exclusions.read_text(encoding="utf-8"))
    return {e["scene"]: e["reason"] for e in data.get("multilum", []) if G5_MARK in e["reason"]}


def calibration_scenes(root: Path, excluded: set[str], k: int) -> list[str]:
    """k train scenes outside every exclusion and the DEV building, by sha256 rank."""
    from extra_cells import list_train_scenes

    pool = [s for s in list_train_scenes(root) if s not in excluded]
    return sorted(pool, key=lambda s: hashlib.sha256(f"13b-calibration:{s}".encode()).hexdigest())[
        :k
    ]


def run_scene(root: Path, scene: str) -> tuple[dict, list[int]]:
    files = sorted(p.name for p in (root / scene).glob("dir_*_mip2.jpg"))
    files.sort(key=lambda f: int(f.split("_")[1]))
    imgs = [_gray(root / scene / f) for f in files]
    res = fit_scene(imgs, files)
    h, w = imgs[0].shape[:2]
    return res, [w, h]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--out-config", default=str(REPO / "configs" / "multilum_drift.json"))
    ap.add_argument("--calibration", type=int, default=N_CALIBRATION)
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) // 2))
    args = ap.parse_args()
    from gconbench.utils.paths import data_root, runs_root

    root = data_root() / "multilum" / "train"
    exc_path = REPO / "configs" / "training_exclusions.json"
    targets = g5_scenes(exc_path)
    from training_exclusions import load_exclusions

    excluded = set(load_exclusions("multilum", exc_path))
    calib = calibration_scenes(root, excluded, args.calibration)
    out_dir = runs_root() / "gt_audit" / "multilum_drift"
    out_dir.mkdir(parents=True, exist_ok=True)
    scenes, report, pair_rows = {}, {}, []
    jobs = [("target", s) for s in sorted(targets)] + [("calibration", s) for s in calib]
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=min(len(jobs), args.workers)) as pool:  # one scene each
        futures = {s: pool.submit(run_scene, root, s) for _, s in jobs}
        results = {s: f.result() for s, f in futures.items()}
    for role, s in jobs:
        res, wh = results[s]
        verdict, why = (
            final_verdict(s, res["verdict"]) if role == "target" else (res["verdict"], None)
        )
        report[s] = dict(
            role=role, verdict=verdict, rule_verdict=res["verdict"], **res["validation"]
        )
        pair_rows += [dict(scene=s, role=role, **r) for r in res["pairs"]]
        if role == "target":
            scenes[s] = dict(
                verdict=verdict,
                rule_verdict=res["verdict"],
                **({"override": why} if why else {}),
                replaces_exclusion=targets[s],
                native_wh=wh,
                validation=res["validation"],
                offsets_px={f: [round(v, 4) for v in o] for f, o in res["offsets_px"].items()},
            )
        v = res["validation"]
        print(
            f"[{role}] {s}: {verdict} (rule {res['verdict']})  fitted {v['n_fitted']}/{v['n_illums']}  "
            f"reliable {v['n_reliable']}/{v['n_pairs']}  cv p95 {v['cv_p95_px']} max "
            f"{v['cv_max_px']}  two-mode {v['two_mode_pairs']}  max offset "
            f"{v['max_offset_px']:.2f}  (all scenes {time.time() - t0:.0f}s)",
            flush=True,
        )
    cfg = {
        "_doc": "Measured camera drift of the multilum train scenes excluded by audit item G5."
        " Written by scripts/gt_audit/multilum_drift_fit.py; read by "
        "scripts/training/multilum_drift.py. offsets_px: native px of dir_*_mip2.jpg, where "
        "the illumination's content sits relative to the first fitted one. Only scenes with "
        "verdict relabel are trained on; the rule is in the tool's docstring.",
        "date": date.today().isoformat(),
        "rule": dict(
            cv_p95_max_px=CV_P95_MAX,
            cv_max_max_px=CV_MAX_MAX,
            two_mode_max_frac=TWO_MODE_MAX,
            min_illums=MIN_ILLUMS,
        ),
        "scenes": scenes,
    }
    write_json(Path(args.out_config), cfg)
    import pandas as pd

    pd.DataFrame(pair_rows).to_csv(out_dir / "pairs.csv", index=False)
    write_json(out_dir / "summary.json", report)
    print(json.dumps(report, indent=1, default=float))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
