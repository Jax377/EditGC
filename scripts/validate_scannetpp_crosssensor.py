"""Validate the ScanNet++ CROSS-SENSOR pairing before it becomes training data.

The cross-sensor cell pairs DSLR photographs with iPhone video frames of the same room.
This script checks three assumptions.

  1. the iPhone COLMAP poses live in the SAME world frame as the DSLR ones
     (the docs say both are registered to the laser scan, which is not proof);
  2. `frame_000000.jpg` in the iPhone COLMAP model is video frame 0
     (verified structurally: pose_intrinsic_imu.json has exactly one entry per
     video frame, 10110 for 10110, named frame_%06d);
  3. undistorting the iPhone OPENCV model (k1 ~ 0.064) yields a pinhole image
     that the mesh depth actually reprojects onto.

The check is the same photometric one that validated the DSLR axis: reproject a
DSLR frame's pixels into the pose-matched iPhone camera through mesh depth,
resample, and compare against the unwarped null. If any of the three assumptions
is wrong, the warped ZNCC collapses towards the null. A cross-sensor pair has a
genuinely different sensor, exposure and capture session, so its ceiling is lower
than the 0.96 the DSLR-to-DSLR check reached; the margin over the null is the
signal, not the absolute value.

  python scripts/validate_scannetpp_crosssensor.py --scenes 3 --pairs 4
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
from loguru import logger
from PIL import Image

from gconbench.data.renderers.gtwarp import reproject
from gconbench.data.scannetpp import MESH_REL, load_scene, read_colmap_poses, render_depth
from gconbench.utils.paths import data_root

DOWNSCALE = 4


def read_iphone_camera(path: Path) -> tuple[np.ndarray, np.ndarray]:
    """(K, dist) for the iPhone OPENCV model."""
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.startswith("#") or not line.strip():
            continue
        p = line.split()
        if p[1] != "OPENCV":
            raise ValueError(f"expected OPENCV iphone camera, got {p[1]}")
        fx, fy, cx, cy, k1, k2, p1, p2 = (float(v) for v in p[4:12])
        k = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]], dtype=np.float64)
        return k, np.array([k1, k2, p1, p2], dtype=np.float64)
    raise ValueError(f"no camera in {path}")


def decode_frames(video: Path, indices: set[int]) -> dict[int, np.ndarray]:
    """Sequential decode; seeking an mkv per frame is slower and less reliable."""
    cap = cv2.VideoCapture(str(video))
    out, i, want = {}, 0, max(indices) if indices else -1
    while i <= want:
        ok, frame = cap.read()
        if not ok:
            break
        if i in indices:
            out[i] = frame
        i += 1
    cap.release()
    return out


def zncc(a: np.ndarray, b: np.ndarray, m: np.ndarray) -> float:
    if m.sum() < 500:
        return float("nan")
    x, y = a[m].astype(np.float64), b[m].astype(np.float64)
    x, y = x - x.mean(), y - y.mean()
    d = np.sqrt((x * x).sum() * (y * y).sum())
    return float((x * y).sum() / d) if d > 0 else float("nan")


def pose_distance(a: np.ndarray, b: np.ndarray) -> tuple[float, float]:
    """Camera-centre distance (m) and optical-axis angle (deg) between two poses."""
    ca = -a[:3, :3].T @ a[:3, 3]
    cb = -b[:3, :3].T @ b[:3, 3]
    za, zb = a[:3, :3][2], b[:3, :3][2]
    ang = np.degrees(np.arccos(np.clip(float(za @ zb), -1, 1)))
    return float(np.linalg.norm(ca - cb)), ang


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--scenes", type=int, default=3)
    ap.add_argument("--pairs", type=int, default=4)
    ap.add_argument("--max-centre-m", type=float, default=0.5)
    ap.add_argument("--max-angle-deg", type=float, default=25.0)
    args = ap.parse_args(argv)

    cfg = json.loads(
        (Path(__file__).resolve().parents[1] / "configs" / "scannetpp_eval_scenes.json").read_text(
            encoding="utf-8"
        )
    )
    root = data_root() / "scannetpp" / "data"
    rows = []
    for scene_id in cfg["train"][: args.scenes]:
        sdir = root / scene_id
        ip_dir = sdir / "iphone"
        if not (ip_dir / "rgb.mkv").is_file() or not (ip_dir / "colmap" / "images.txt").is_file():
            logger.warning(f"{scene_id}: no iphone data, skipping")
            continue
        scene = load_scene(sdir)
        ip_poses = read_colmap_poses(ip_dir / "colmap" / "images.txt")
        ip_k, ip_dist = read_iphone_camera(ip_dir / "colmap" / "cameras.txt")
        logger.info(f"{scene_id}: {len(scene.good_frames)} dslr, {len(ip_poses)} iphone registered")

        # nearest iphone frame for a spread of DSLR anchors
        anchors = list(scene.good_frames)[:: max(1, len(scene.good_frames) // (args.pairs * 3))]
        chosen = []
        for a in anchors:
            best = min(
                ((n, *pose_distance(a.t_wc, p)) for n, p in ip_poses.items()), key=lambda t: t[1]
            )
            if best[1] <= args.max_centre_m and best[2] <= args.max_angle_deg:
                chosen.append((a, best[0], best[1], best[2]))
            if len(chosen) >= args.pairs:
                break
        if not chosen:
            logger.warning(f"{scene_id}: no pose-matched cross-sensor pair within tolerance")
            continue

        idx = {int(Path(n).stem.split("_")[1]) for _, n, _, _ in chosen}
        frames = decode_frames(ip_dir / "rgb.mkv", idx)

        w, h = scene.width // DOWNSCALE, scene.height // DOWNSCALE
        k_d = scene.k.copy()
        k_d[:2] /= DOWNSCALE
        for a, ip_name, dist_m, ang in chosen:
            fi = int(Path(ip_name).stem.split("_")[1])
            if fi not in frames:
                continue
            ip_full = cv2.undistort(frames[fi], ip_k, ip_dist)
            iw, ih = ip_full.shape[1] // DOWNSCALE, ip_full.shape[0] // DOWNSCALE
            ip_small = cv2.cvtColor(cv2.resize(ip_full, (iw, ih)), cv2.COLOR_BGR2GRAY)
            k_i = ip_k.copy()
            k_i[:2] /= DOWNSCALE

            depth = render_depth(sdir / MESH_REL, k_d, a.t_wc, w, h)
            u, v, _ = reproject(depth, k_d, a.t_wc[:3], ip_poses[ip_name][:3], k_dst=k_i)
            inside = np.isfinite(u) & (u >= 0) & (u < iw - 1) & (v >= 0) & (v < ih - 1)
            valid = inside & np.isfinite(depth)
            if valid.sum() < 1000:
                continue
            ga = np.asarray(Image.open(a.image).convert("L").resize((w, h), Image.BILINEAR))
            ui = np.clip(np.rint(np.where(inside, u, 0)).astype(int), 0, iw - 1)
            vi = np.clip(np.rint(np.where(inside, v, 0)).astype(int), 0, ih - 1)
            warped = ip_small[vi, ui]
            null_ref = cv2.resize(ip_small, (w, h))
            r = (zncc(ga, warped, valid), zncc(ga, null_ref, valid), dist_m, ang, valid.mean())
            rows.append(r)
            logger.info(
                f"  {a.name} <-> {ip_name}  centre {dist_m:.2f}m  angle {ang:.1f}deg  "
                f"valid {r[4]:.2f}  ZNCC warped {r[0]:.3f} vs null {r[1]:.3f}"
            )

    if not rows:
        logger.error("no cross-sensor pairs measured")
        return 1
    w_ = np.array([r[0] for r in rows])
    n_ = np.array([r[1] for r in rows])
    logger.info(
        f"\n{len(rows)} cross-sensor pairs: median ZNCC warped {np.nanmedian(w_):.3f}, "
        f"null {np.nanmedian(n_):.3f}, margin {np.nanmedian(w_ - n_):+.3f}"
    )
    ok = np.nanmedian(w_) > 0.45 and np.nanmedian(w_ - n_) > 0.15
    if ok:
        logger.success("cross-sensor pairing VALIDATED (shared world frame + undistortion)")
    else:
        logger.error("cross-sensor pairing NOT validated; do not train on it")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
