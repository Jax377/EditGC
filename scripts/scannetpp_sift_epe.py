"""SIFT end-point screen of a ScanNet++ DSLR ladder: does the label land where the photo says?

The ladder's label (scannetpp_pairs) projects laser-mesh depth with COLMAP poses, which are
registered to the mesh separately. The GT audit of 2026-10-11 found one held-out scene
(0796447f4b) whose COLMAP scale is about 12 % off the mesh: its labels miss by 4.0 px
median against 0.48 px on DEV and 0.69 px on the test tier, yet it passed the ZNCC check
(0.983), because only an end-point check at native resolution sees a few-pixel error. That
audit script lived in a session scratchpad and was never committed; this is its rebuild,
for the pose QC of the ScanNet++ exam (and any rebuilt ladder).

Per non-identity pair:
  * SIFT on both native frames, ratio test 0.8, USAC_MAGSAC fundamental inliers (1 px):
    the recipe of scripts/scorer_camera_qc.py;
  * the label's landing of every inlier keypoint of A, computed exactly per keypoint: a ray
    through the keypoint (pixel centres at +0.5, the camera_rays convention, since the
    undistorted intrinsics put cx at W/2) is cast against the mesh for planar depth, the
    3D point is projected into B; NaN where the mesh has no surface, the point is behind B
    or outside B's frame, or B's own ray hits a surface more than OCCL_REL nearer
    (occluded in B);
  * keypoints in an anonymised region of A or B are not used;
  * end-point error = distance in native B px between the landing and the SIFT match.
A pair counts only with at least MIN_USED usable inliers (on wide baselines with fewer,
MAGSAC can accept a wrong fundamental on repeated structure). The pose QC rule (issue
16): a scene passes iff at least MIN_PAIRS pairs count and the median of their median
errors is at most GATE_PX; it is flagged "epe" above the gate and "unverifiable" with
fewer counting pairs (a fail too). GATE_PX, MIN_USED and MIN_PAIRS mirror
scorer_camera_qc.py (a test checks). --scenes screens scenes with no pair as well: they
appear as unverifiable rather than missing.

Outputs (under --out-dir): <run>_pairs.csv (one row per pair) and <run>_scenes.json
(per scene and the flags). CPU only; reads images, masks, poses and meshes.

  python scripts/scannetpp_sift_epe.py --manifest runs/scannetpp_dev/manifest.jsonl
  python scripts/scannetpp_sift_epe.py --manifest runs/scannetpp_test/manifest.jsonl \\
      --scenes 0796447f4b 09a6767fc2
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np

GATE_PX = 2.0
MIN_USED = 50
MIN_PAIRS = 3
OCCL_REL = 0.02  # B's ray may hit a surface at most 2 % nearer than the point itself


def _cast(mesh_path, rays: np.ndarray) -> np.ndarray:
    import open3d as o3d

    from gconbench.data.scannetpp import _scene_geometry

    if not len(rays):
        return np.zeros(0)
    hit = _scene_geometry(str(mesh_path)).cast_rays(o3d.core.Tensor(rays.astype(np.float32)))
    t = hit["t_hit"].numpy().astype(np.float64)
    return np.where(np.isfinite(t) & (t > 0), t, np.nan)


def _rays(k: np.ndarray, t_wc: np.ndarray, u: np.ndarray, v: np.ndarray):
    """Rays through continuous pixel coordinates (u, v) with camera-space direction z == 1,
    so the cast's ray parameter is planar Z. Returns (rays (N, 6), camera directions)."""
    d_cam = np.stack([(u - k[0, 2]) / k[0, 0], (v - k[1, 2]) / k[1, 1], np.ones_like(u)], -1)
    r, t = t_wc[:3, :3], t_wc[:3, 3]
    centre = -r.T @ t
    rays = np.concatenate([np.broadcast_to(centre, d_cam.shape), d_cam @ r], axis=1)
    return rays, d_cam


def label_landing(
    mesh_path, k: np.ndarray, t_a: np.ndarray, t_b: np.ndarray, pts_cv, w: int, h: int
) -> np.ndarray:
    """(N, 2) landing in B (OpenCV pixel coordinates, centres at integers) of A's keypoints
    `pts_cv` under the mesh + pose label; NaN rows where the label has no answer."""
    p = np.asarray(pts_cv, dtype=np.float64).reshape(-1, 2)
    out = np.full_like(p, np.nan)
    if not len(p):
        return out
    rays_a, d_a = _rays(k, t_a, p[:, 0] + 0.5, p[:, 1] + 0.5)
    z_a = _cast(mesh_path, rays_a)
    ra, ta = t_a[:3, :3], t_a[:3, 3]
    rb, tb = t_b[:3, :3], t_b[:3, 3]
    x_world = (d_a * z_a[:, None] - ta) @ ra  # R_a^T (x_cam - t_a), row-wise
    x_b = x_world @ rb.T + tb
    z_b = x_b[:, 2]
    with np.errstate(invalid="ignore", divide="ignore"):
        ub = k[0, 0] * x_b[:, 0] / z_b + k[0, 2]
        vb = k[1, 1] * x_b[:, 1] / z_b + k[1, 2]
    ok = np.isfinite(z_a) & (z_b > 0) & np.isfinite(ub) & np.isfinite(vb)
    ok &= (ub - 0.5 >= 0) & (ub - 0.5 <= w - 1) & (vb - 0.5 >= 0) & (vb - 0.5 <= h - 1)
    if ok.any():
        rays_b, _ = _rays(k, t_b, ub[ok], vb[ok])
        z_hit = _cast(mesh_path, rays_b)
        vis = np.isfinite(z_hit) & (z_hit >= z_b[ok] * (1.0 - OCCL_REL))
        ok[np.where(ok)[0][~vis]] = False
    out[ok, 0] = ub[ok] - 0.5
    out[ok, 1] = vb[ok] - 0.5
    return out


def sift_inliers(a: np.ndarray, b: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """scripts/scorer_camera_qc.py _sift_inliers, unchanged recipe."""
    import cv2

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


def _valid_at(mask: np.ndarray | None, pts: np.ndarray) -> np.ndarray:
    if mask is None:
        return np.ones(len(pts), dtype=bool)
    h, w = mask.shape
    x = np.clip(np.round(pts[:, 0]).astype(int), 0, w - 1)
    y = np.clip(np.round(pts[:, 1]).astype(int), 0, h - 1)
    return mask[y, x]


def screen_pair(img_a, img_b, mask_a, mask_b, mesh_path, k, t_a, t_b) -> dict:
    """End-point error of one pair. Images RGB uint8 (native), masks bool (True = usable)
    or None."""
    pa, pb = sift_inliers(img_a, img_b)
    out = {"n_inliers": len(pa)}
    if not len(pa):
        return {**out, "n_used": 0, "epe_median": float("nan"), "epe_p90": float("nan")}
    h, w = img_b.shape[:2]
    lab = label_landing(mesh_path, k, t_a, t_b, pa, w, h)
    ok = np.isfinite(lab).all(axis=1) & _valid_at(mask_a, pa) & _valid_at(mask_b, pb)
    epe = np.linalg.norm(lab[ok] - pb[ok], axis=1)
    return {
        **out,
        "n_used": int(ok.sum()),
        "epe_median": float(np.median(epe)) if len(epe) else float("nan"),
        "epe_p90": float(np.quantile(epe, 0.9)) if len(epe) else float("nan"),
    }


def scene_verdict(rows: list[dict], gate_px: float = GATE_PX) -> dict:
    """The pose QC rule: pass iff at least MIN_PAIRS well-matched pairs and the
    median of their median errors is at most gate_px. Fewer well-matched pairs (including
    a scene with no pair at all) is flagged "unverifiable" and fails."""
    good = [r["epe_median"] for r in rows if r["n_used"] >= MIN_USED]
    epe = float(np.median(good)) if good else float("nan")
    flags = []
    if len(good) < MIN_PAIRS:
        flags.append("unverifiable")
    elif epe > gate_px:
        flags.append("epe")
    return {
        "pairs": len(rows),
        "well_matched": len(good),
        "median_epe_px": epe,
        "flags": flags,
        "pass": not flags,
    }


def _load_rgb(path: Path) -> np.ndarray:
    from PIL import Image

    return np.asarray(Image.open(path).convert("RGB"))


def main(argv: list[str] | None = None) -> int:
    from gconbench.data.scannetpp import MESH_REL, anon_valid_mask, load_scene
    from gconbench.utils.paths import data_root, runs_root

    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--manifest", required=True, help="a scannetpp_pairs manifest")
    ap.add_argument("--scenes", nargs="*", default=None, help="only these scenes")
    ap.add_argument("--gate-px", type=float, default=GATE_PX)
    ap.add_argument("--out-dir", default=None, help="default <runs root>/scannetpp_qc")
    a = ap.parse_args(argv)

    manifest = Path(a.manifest)
    run = manifest.parent.name
    rows_in = [json.loads(x) for x in manifest.read_text(encoding="utf-8").splitlines() if x]
    rows_in = [r for r in rows_in if r["source_id"] == "scannetpp_pairs"]
    by_scene: dict[str, list[dict]] = {}
    for r in rows_in:
        pv = r["provenance"]
        if pv["frame_a"] == pv["frame_b"]:
            continue  # an identity anchor is exact by construction and says nothing
        if a.scenes and pv["scene"] not in a.scenes:
            continue
        by_scene.setdefault(pv["scene"], []).append(r)
    out_dir = Path(a.out_dir) if a.out_dir else runs_root() / "scannetpp_qc"
    out_dir.mkdir(parents=True, exist_ok=True)
    rows, scenes = [], {}
    t0 = time.time()
    for s in sorted(set(by_scene) | set(a.scenes or [])):
        if s not in by_scene:  # asked for, but the ladder has no pair of it: unverifiable
            scenes[s] = scene_verdict([], a.gate_px)
            print(f"{s}: no non-identity pair in the manifest; {scenes[s]}", flush=True)
            continue
        sd = data_root() / "scannetpp" / "data" / s
        scene = load_scene(sd)
        frames = {f.name: f for f in scene.frames}
        mesh = sd / MESH_REL
        rs = []
        for r in by_scene[s]:
            pv = r["provenance"]
            fa, fb = frames[pv["frame_a"]], frames[pv["frame_b"]]
            ia, ib = _load_rgb(fa.image), _load_rgb(fb.image)
            ma = anon_valid_mask(fa.mask, ia.shape[0], ia.shape[1])
            mb = anon_valid_mask(fb.mask, ib.shape[0], ib.shape[1])
            res = screen_pair(ia, ib, ma, mb, mesh, scene.k, fa.t_wc, fb.t_wc)
            rs.append(
                {
                    "pair_id": r["pair_id"],
                    "scene": s,
                    "frame_a": pv["frame_a"],
                    "frame_b": pv["frame_b"],
                    "flow_target": pv["flow_target"],
                    "warp_magnitude": pv["warp_magnitude"],
                    **res,
                }
            )
        rows += rs
        scenes[s] = scene_verdict(rs, a.gate_px)
        print(f"{s}: {scenes[s]} ({time.time() - t0:.0f} s)", flush=True)
    if not rows:
        print("no non-identity scannetpp_pairs rows selected")
        return 1
    with (out_dir / f"{run}_pairs.csv").open("w", newline="", encoding="utf-8") as fh:
        wr = csv.DictWriter(fh, fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)
    good = [r["epe_median"] for r in rows if r["n_used"] >= MIN_USED]
    summary = {
        "manifest": str(manifest),
        "gate_px": a.gate_px,
        "min_used": MIN_USED,
        "min_pairs": MIN_PAIRS,
        "occl_rel": OCCL_REL,
        "pairs": len(rows),
        "well_matched_pairs": len(good),
        "well_matched_epe_median_px": float(np.median(good)) if good else float("nan"),
        "flagged": {s: v["flags"] for s, v in scenes.items() if v["flags"]},
        "scenes": scenes,
    }
    (out_dir / f"{run}_scenes.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    print(json.dumps({k: v for k, v in summary.items() if k != "scenes"}), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
