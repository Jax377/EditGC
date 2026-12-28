"""Cache the ScanNet++ CROSS-SENSOR cell: pose-matched DSLR / iPhone pairs.

The ablations found the crossed cell is the main teacher of invariance, and every
crossed cell in the recipe is synthetic (intrinsic rebuilds, homography warps,
multilum relight). This is the real one: the same room photographed by two
different cameras, in different sessions, under different exposure, with the
geometry between them known from the laser scan.

Validated before building (`scripts/validate_scannetpp_crosssensor.py`): the
iPhone COLMAP poses share the DSLR's world frame, `frame_%06d` indexes the video
1:1, and undistorting the iPhone OPENCV model gives a pinhole the mesh depth
reprojects onto. Median ZNCC 0.824 against a 0.150 unwarped null.

Direction matters. The iPhone's 67 deg field of view sits inside the DSLR's
124 deg, so an iPhone frame is almost entirely covisible with a nearby DSLR
frame while the reverse is only ~20%. The iPhone is therefore the SOURCE.

Disk discipline: iPhone frames are cached at `FRAME_WIDTH` rather than their
native 1920 px, because training resizes to 560 anyway, and only pose-matched
frames are kept. Budget is roughly 40 MB per scene instead of 700.

  python scripts/training/scannetpp_crossed_prep.py --max-pairs-per-scene 60

Depth is rendered for BOTH cameras. RoMa's `warp_kpts` builds its valid mask as
`nonzero * covisible * consistent`, where `consistent` compares the warped source
depth against the TARGET depth sampled at the warped location. A target side
without depth makes the relative error 1.0 everywhere, the mask empty, and the
cell silently worthless.

Writes `data/scannetpp/_train_cache/<scene>/crossed/` (frames, depth, depth_dslr,
index.npz). Idempotent per scene; a rerun only decodes video if a frame is
actually missing, since the decode dominates the cost.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
from loguru import logger

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from gconbench.data.scannetpp import (
    MESH_REL,
    cached_depth_grid,
    load_scene,
    read_colmap_poses,
    render_depth,
    undistort_source_mask,
)
from gconbench.utils.paths import data_root

FRAME_WIDTH = 960  # iPhone frames cached at half native; training resizes to 560
DEPTH_WIDTH = 560


def read_iphone_camera(path: Path) -> tuple[np.ndarray, np.ndarray, int, int]:
    """(K, distortion, width, height) of the OPENCV iPhone model in cameras.txt."""
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.startswith("#") or not line.strip():
            continue
        p = line.split()
        if p[1] != "OPENCV":
            raise ValueError(f"expected OPENCV iphone camera, got {p[1]}")
        fx, fy, cx, cy, k1, k2, p1, p2 = (float(v) for v in p[4:12])
        return (
            np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]], dtype=np.float64),
            np.array([k1, k2, p1, p2], dtype=np.float64),
            int(p[2]),
            int(p[3]),
        )
    raise ValueError(f"no camera in {path}")


def iphone_depth_camera(k: np.ndarray, width: int, height: int) -> tuple[np.ndarray, int, int]:
    """Intrinsics and size of the iPhone depth grid: DEPTH_WIDTH px wide, scaled by
    the IMAGE size. The first build scaled by the principal point (560 / (2 cx)) and
    rounded the height from cy, which registered depth and image with different
    factors: up to 6.4 px at the far corner of the 560x560 training grid in 72 of 75
    scenes (audit 2026-10-11). Caches built before that fix carry the old grid."""
    return cached_depth_grid(k, width, height, DEPTH_WIDTH)


def crossed_excluded(cfg: dict) -> set[str]:
    """Scenes the cross-sensor cell must not use (``crossed_exclude`` in
    configs/scannetpp_eval_scenes.json; 0452249a1e: COLMAP fx 12.6 % off ARKit)."""
    return set(cfg.get("crossed_exclude", []))


def pose_distance(a: np.ndarray, b: np.ndarray) -> tuple[float, float]:
    ca, cb = -a[:3, :3].T @ a[:3, 3], -b[:3, :3].T @ b[:3, 3]
    ang = np.degrees(np.arccos(np.clip(float(a[:3, :3][2] @ b[:3, :3][2]), -1, 1)))
    return float(np.linalg.norm(ca - cb)), ang


def build_scene(
    sdir: Path, out: Path, max_pairs: int, max_centre_m: float, max_angle_deg: float
) -> int:
    ip_dir = sdir / "iphone"
    if not (ip_dir / "rgb.mkv").is_file() or not (ip_dir / "colmap" / "images.txt").is_file():
        return 0
    scene = load_scene(sdir)
    ip_poses = read_colmap_poses(ip_dir / "colmap" / "images.txt")
    if not ip_poses:
        return 0
    ip_k, ip_dist, ip_w, ip_h = read_iphone_camera(ip_dir / "colmap" / "cameras.txt")

    # iPhone is the source; match each to its nearest DSLR frame
    dslr = list(scene.good_frames)
    matches = []
    for name, p in sorted(ip_poses.items()):
        # rank by centre distance with the view angle folded in (1 m ~ 60 deg),
        # so a close-but-backwards DSLR frame does not win
        scored = [(pose_distance(p, f.t_wc), f) for f in dslr]
        (dist_m, angle), best = min(scored, key=lambda t: t[0][0] + t[0][1] / 60.0)
        if dist_m <= max_centre_m and angle <= max_angle_deg:
            matches.append((name, best, dist_m, angle))
    if not matches:
        return 0
    if len(matches) > max_pairs:  # spread across the capture, not the first N
        step = len(matches) / max_pairs
        matches = [matches[int(i * step)] for i in range(max_pairs)]

    frames_dir, depth_dir = out / "frames", out / "depth"
    frames_dir.mkdir(parents=True, exist_ok=True)
    depth_dir.mkdir(parents=True, exist_ok=True)

    wanted = {int(Path(n).stem.split("_")[1]): n for n, *_ in matches}
    kept = {
        n: frames_dir / f"{Path(n).stem}.jpg"
        for n in wanted.values()
        if (frames_dir / f"{Path(n).stem}.jpg").is_file()
    }
    todo = {i: n for i, n in wanted.items() if n not in kept}
    cap = cv2.VideoCapture(str(ip_dir / "rgb.mkv")) if todo else None
    i = 0
    target = max(todo) if todo else -1
    while cap is not None and i <= target:
        ok, frame = cap.read()
        if not ok:
            break
        if i in todo:
            und = cv2.undistort(frame, ip_k, ip_dist)
            scale = FRAME_WIDTH / und.shape[1]
            small = cv2.resize(und, (FRAME_WIDTH, round(und.shape[0] * scale)))
            dst = frames_dir / f"{Path(wanted[i]).stem}.jpg"
            cv2.imwrite(str(dst), small, [cv2.IMWRITE_JPEG_QUALITY, 92])
            kept[todo[i]] = dst
        i += 1
    if cap is not None:
        cap.release()

    k_depth, _, dh = iphone_depth_camera(ip_k, ip_w, ip_h)
    # Undistorting with the original K leaves the frame corners without a source
    # (black); the mesh depth is valid there, so they would be labelled matchable.
    # Mark them as holes in the cached depth (NaN -> 0 -> gate 1 in the loader).
    no_source = ~undistort_source_mask(ip_k, ip_dist, ip_w, ip_h)
    no_source = (
        cv2.resize(no_source.astype(np.uint8), (DEPTH_WIDTH, dh), interpolation=cv2.INTER_NEAREST)
        > 0
    )
    dslr_depth_dir = out / "depth_dslr"
    dslr_depth_dir.mkdir(parents=True, exist_ok=True)
    k_dslr_depth, _, dslr_dh = cached_depth_grid(scene.k, scene.width, scene.height, DEPTH_WIDTH)

    rows = []
    for name, dslr_frame, dist_m, angle in matches:
        if name not in kept:
            continue
        dpath = depth_dir / f"{Path(name).stem}.npy"
        if not dpath.is_file():
            d = render_depth(sdir / MESH_REL, k_depth, ip_poses[name], DEPTH_WIDTH, dh).astype(
                np.float16
            )
            d[no_source] = np.nan
            np.save(dpath, d)
        bpath = dslr_depth_dir / f"{Path(dslr_frame.name).stem}.npy"
        if not bpath.is_file():
            db = render_depth(
                sdir / MESH_REL, k_dslr_depth, dslr_frame.t_wc, DEPTH_WIDTH, dslr_dh
            ).astype(np.float16)
            np.save(bpath, db)
        rows.append(
            (
                str(kept[name].relative_to(data_root())).replace("\\", "/"),
                str(dslr_frame.image.relative_to(data_root())).replace("\\", "/"),
                Path(name).stem,
                Path(dslr_frame.name).stem,
                dist_m,
                angle,
            )
        )
    if not rows:
        return 0
    np.savez(
        out / "index.npz",
        iphone_image=np.array([r[0] for r in rows]),
        dslr_image=np.array([r[1] for r in rows]),
        iphone_name=np.array([r[2] for r in rows]),
        dslr_name=np.array([r[3] for r in rows]),
        iphone_pose=np.stack([ip_poses[f"{r[2]}.jpg"] for r in rows]),
        dslr_pose=np.stack([next(f.t_wc for f in dslr if Path(f.name).stem == r[3]) for r in rows]),
        k_iphone=k_depth,
        k_dslr=k_dslr_depth,
        depth_size=np.array([DEPTH_WIDTH, dh]),
        dslr_depth_size=np.array([DEPTH_WIDTH, dslr_dh]),
        match=np.array([[r[4], r[5]] for r in rows]),
    )
    return len(rows)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--slice", default="train", choices=["train", "test"])
    ap.add_argument("--max-pairs-per-scene", type=int, default=60)
    ap.add_argument("--max-centre-m", type=float, default=1.0)
    ap.add_argument("--max-angle-deg", type=float, default=40.0)
    ap.add_argument("--max-scenes", type=int, default=None)
    args = ap.parse_args(argv)

    cfg = json.loads(
        (Path(__file__).resolve().parents[2] / "configs" / "scannetpp_eval_scenes.json").read_text(
            encoding="utf-8"
        )
    )
    root = data_root() / "scannetpp"
    scenes = cfg[args.slice][: args.max_scenes] if args.max_scenes else cfg[args.slice]
    excluded = crossed_excluded(cfg)
    total = 0
    for i, sid in enumerate(scenes, 1):
        if sid in excluded:
            logger.info(f"[{i}/{len(scenes)}] {sid}: excluded (crossed_exclude)")
            continue
        out = root / "_train_cache" / sid / "crossed"
        if (out / "index.npz").is_file():
            n = int(np.load(out / "index.npz")["iphone_image"].shape[0])
            logger.info(f"[{i}/{len(scenes)}] {sid}: cached ({n})")
            total += n
            continue
        n = build_scene(
            root / "data" / sid,
            out,
            args.max_pairs_per_scene,
            args.max_centre_m,
            args.max_angle_deg,
        )
        total += n
        logger.info(f"[{i}/{len(scenes)}] {sid}: {n} cross-sensor pairs")
    logger.success(f"{args.slice}: {total} cross-sensor pairs across {len(scenes)} scenes")
    return 0


if __name__ == "__main__":
    sys.exit(main())
