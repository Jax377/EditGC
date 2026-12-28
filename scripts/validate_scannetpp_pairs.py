"""Validate the ScanNet++ pose/depth conventions on real frame pairs, before any
pair of this dataset is scored.

Resample frame B onto frame A using the ground-truth flow to check whether
the resulting image matches frame A.

  ZNCC(A, B resampled through the GT flow)   should be high
  ZNCC(A, B untouched)                       is the null it must beat

If the extrinsics were camera-to-world instead of world-to-camera, or the
intrinsics came from the fisheye COLMAP model, the warped ZNCC would collapse
towards (or below) the null. A large margin over the null is the evidence that
the labels are usable.

  python scripts/validate_scannetpp_pairs.py --scenes 3 --pairs 4

Uses only the DEV slice (configs/scannetpp_eval_scenes.json), never FINAL.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from loguru import logger
from PIL import Image

from gconbench.data.renderers.gtwarp import reproject
from gconbench.data.scannetpp import (
    MESH_REL,
    Scene,
    anon_valid_mask,
    load_scene,
    render_depth,
)
from gconbench.utils.paths import data_root

DOWNSCALE = 4  # validation runs at 1/4 res; the convention does not depend on scale


def zncc(a: np.ndarray, b: np.ndarray, valid: np.ndarray) -> float:
    if valid.sum() < 500:
        return float("nan")
    x, y = a[valid].astype(np.float64), b[valid].astype(np.float64)
    x, y = x - x.mean(), y - y.mean()
    denom = np.sqrt((x * x).sum() * (y * y).sum())
    return float((x * y).sum() / denom) if denom > 0 else float("nan")


def load_gray(path: Path, width: int, height: int) -> np.ndarray:
    return np.asarray(Image.open(path).convert("L").resize((width, height), Image.BILINEAR))


def scaled_intrinsics(k: np.ndarray, factor: int) -> np.ndarray:
    out = k.copy()
    out[:2] /= factor
    return out


def check_pair(scene: Scene, ia: int, ib: int, mesh: Path) -> dict | None:
    w, h = scene.width // DOWNSCALE, scene.height // DOWNSCALE
    k = scaled_intrinsics(scene.k, DOWNSCALE)
    fa, fb = scene.good_frames[ia], scene.good_frames[ib]

    depth = render_depth(mesh, k, fa.t_wc, w, h)
    u, v, _ = reproject(depth, k, fa.t_wc[:3], fb.t_wc[:3])  # gtwarp takes 3x4 Rt

    yy, xx = np.mgrid[0:h, 0:w].astype(np.float64)
    flow = np.hypot(u - xx, v - yy)
    inside = np.isfinite(u) & (u >= 0) & (u < w - 1) & (v >= 0) & (v < h - 1)
    valid = inside & anon_valid_mask(fa.mask, h, w) & np.isfinite(depth)
    if valid.sum() < 1000:
        return None

    ga, gb = load_gray(fa.image, w, h), load_gray(fb.image, w, h)
    # nearest-neighbour resample of B through the GT flow; bilinear would blur the
    # comparison in favour of a wrong convention, nearest keeps it honest
    ui = np.clip(np.rint(np.where(inside, u, 0)).astype(int), 0, w - 1)
    vi = np.clip(np.rint(np.where(inside, v, 0)).astype(int), 0, h - 1)
    warped = gb[vi, ui]

    return {
        "scene": scene.scene_id,
        "a": fa.name,
        "b": fb.name,
        "median_flow_px": float(np.median(flow[valid])) * DOWNSCALE,
        "hole_frac": float(np.mean(~np.isfinite(depth))),
        "valid_frac": float(valid.mean()),
        "zncc_warped": zncc(ga, warped, valid),
        "zncc_null": zncc(ga, gb, valid),
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--scenes", type=int, default=3)
    ap.add_argument("--pairs", type=int, default=4)
    ap.add_argument("--stride", type=int, default=8, help="frame index gap inside a scene")
    args = ap.parse_args(argv)

    cfg = json.loads(
        (Path(__file__).resolve().parents[1] / "configs" / "scannetpp_eval_scenes.json").read_text(
            encoding="utf-8"
        )
    )
    root = data_root() / "scannetpp" / "data"
    rows = []
    for scene_id in cfg["dev"][: args.scenes]:
        scene = load_scene(root / scene_id)
        mesh = root / scene_id / MESH_REL
        good = scene.good_frames
        logger.info(
            f"{scene_id}: {len(scene.frames)} frames, {len(good)} good, "
            f"{scene.width}x{scene.height}, fl={scene.k[0, 0]:.1f}"
        )
        for i in range(args.pairs):
            a = i * args.stride
            b = a + args.stride
            if b >= len(good):
                break
            r = check_pair(scene, a, b, mesh)
            if r:
                rows.append(r)
                logger.info(
                    f"  {r['a']}->{r['b']}  flow {r['median_flow_px']:6.1f}px  "
                    f"holes {r['hole_frac']:.2f}  valid {r['valid_frac']:.2f}  "
                    f"ZNCC warped {r['zncc_warped']:.3f} vs null {r['zncc_null']:.3f}"
                )
    if not rows:
        logger.error("no usable pairs")
        return 1
    warped = np.array([r["zncc_warped"] for r in rows])
    null = np.array([r["zncc_null"] for r in rows])
    logger.info(
        f"\n{len(rows)} pairs: median ZNCC warped {np.nanmedian(warped):.3f}, "
        f"null {np.nanmedian(null):.3f}, margin {np.nanmedian(warped - null):+.3f}"
    )
    ok = np.nanmedian(warped) > 0.6 and np.nanmedian(warped - null) > 0.15
    logger.success("conventions VALIDATED") if ok else logger.error(
        "conventions NOT validated: the GT flow does not align the images"
    )
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
