"""Precompute the ScanNet++ training cell: cached mesh depth + a pair index.

Ray casting the laser-scan mesh costs ~0.1-0.3 s per frame, which is fine for
building an eval ladder and far too slow inside a training loop (run 3 spends
3.4 s on a whole optimizer step). So depth is rendered once per selected frame
and cached, and the pairs a scene can offer are indexed up front.

What is cached, per scene, under ``data/scannetpp/_train_cache/<scene_id>/``:
  depth/<frame>.npy   float16 planar-Z metres at CACHE_WIDTH, NaN in holes
  index.npz           frames, poses, K at cache scale, and the pair list

Pair selection mirrors RoMa's MegaDepth recipe in spirit: keep pairs whose
overlap sits in a usable band, so the loop sees both easy and hard matches. The
overlap proxy is the fraction of A's valid pixels that reproject inside B, which
the same machinery already computes for the eval ladder. Pairs below
``min_overlap`` are unmatchable and pairs above ``max_overlap`` are nearly
identical views; both are wasted supervision.

Scene selection comes from the 2026-08-31 re-pin in
``configs/scannetpp_eval_scenes.json``: the ``train`` key, never ``test``.

  python scripts/training/scannetpp_prep.py --frames-per-scene 240
  python scripts/training/scannetpp_prep.py --slice test --frames-per-scene 80

Idempotent: a scene with an ``index.npz`` and a full depth dir is skipped.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from loguru import logger

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from gconbench.data.renderers.gtwarp import reproject
from gconbench.data.scannetpp import MESH_REL, cached_depth_grid, load_scene, render_depth
from gconbench.utils.paths import data_root

CACHE_DIR = "_train_cache"
CACHE_WIDTH = 560  # depth is cached at 560 px wide, aspect preserved
OVERLAP_DOWN = 8  # overlap is estimated on a coarse grid; it only gates sampling


def scene_frames(scene, limit: int) -> list:
    """Evenly spaced good frames, so one scene contributes varied viewpoints."""
    good = list(scene.good_frames)
    if len(good) <= limit:
        return good
    idx = np.linspace(0, len(good) - 1, limit).round().astype(int)
    return [good[i] for i in sorted(set(idx.tolist()))]


def build_scene(
    scene_dir: Path,
    out_dir: Path,
    frames_per_scene: int,
    min_overlap: float,
    max_overlap: float,
    max_pairs: int,
) -> int:
    scene = load_scene(scene_dir)
    mesh = scene_dir / MESH_REL
    frames = scene_frames(scene, frames_per_scene)
    # K is scaled per axis by the grid actually used (the rounded height gives the
    # vertical axis a slightly different factor; an isotropic K misregistered depth
    # against the resized image by 0.5 px at the bottom row, audit 2026-10-11).
    k, w, h = cached_depth_grid(scene.k, scene.width, scene.height, CACHE_WIDTH)

    depth_dir = out_dir / "depth"
    depth_dir.mkdir(parents=True, exist_ok=True)
    depths = []
    for f in frames:
        dst = depth_dir / f"{Path(f.name).stem}.npy"
        if dst.is_file():
            depths.append(np.load(dst))
            continue
        d = render_depth(mesh, k, f.t_wc, w, h).astype(np.float16)
        np.save(dst, d)
        depths.append(d)

    # coarse overlap between every frame and a window of later frames
    kd = k.copy()
    kd[:2] /= OVERLAP_DOWN
    small = [d[::OVERLAP_DOWN, ::OVERLAP_DOWN].astype(np.float32) for d in depths]
    sh, sw = small[0].shape
    yy, xx = np.mgrid[0:sh, 0:sw].astype(np.float64)
    pairs = []
    for i in range(len(frames)):
        for j in range(i + 1, min(i + 25, len(frames))):
            u, v, _ = reproject(small[i], kd, frames[i].t_wc[:3], frames[j].t_wc[:3])
            inside = np.isfinite(u) & (u >= 0) & (u < sw - 1) & (v >= 0) & (v < sh - 1)
            valid = np.isfinite(small[i])
            n_valid = int(valid.sum())
            if n_valid < 100:
                continue
            overlap = float((inside & valid).sum() / n_valid)
            if not (min_overlap <= overlap <= max_overlap):
                continue
            flow = float(np.median(np.hypot(u - xx, v - yy)[inside & valid])) * OVERLAP_DOWN
            pairs.append((i, j, overlap, flow))
    if len(pairs) > max_pairs:
        step = len(pairs) / max_pairs
        pairs = [pairs[int(t * step)] for t in range(max_pairs)]

    np.savez(
        out_dir / "index.npz",
        names=np.array([f.name for f in frames]),
        images=np.array([str(f.image.relative_to(data_root())).replace("\\", "/") for f in frames]),
        poses=np.stack([f.t_wc for f in frames]).astype(np.float64),
        k=k.astype(np.float64),
        size=np.array([w, h]),
        pairs=np.array(pairs, dtype=np.float64) if pairs else np.zeros((0, 4)),
    )
    return len(pairs)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--slice", default="train", choices=["train", "test"])
    ap.add_argument("--frames-per-scene", type=int, default=240)
    ap.add_argument("--min-overlap", type=float, default=0.25)
    ap.add_argument("--max-overlap", type=float, default=0.92)
    ap.add_argument("--max-pairs", type=int, default=4000)
    ap.add_argument("--max-scenes", type=int, default=None)
    args = ap.parse_args(argv)

    cfg = json.loads(
        (Path(__file__).resolve().parents[2] / "configs" / "scannetpp_eval_scenes.json").read_text(
            encoding="utf-8"
        )
    )
    root = data_root() / "scannetpp"
    scenes = cfg[args.slice][: args.max_scenes] if args.max_scenes else cfg[args.slice]
    total = 0
    for i, scene_id in enumerate(scenes, 1):
        scene_dir = root / "data" / scene_id
        if not (scene_dir / MESH_REL).is_file():
            logger.warning(f"{scene_id}: no mesh, skipping")
            continue
        out_dir = root / CACHE_DIR / scene_id
        if (out_dir / "index.npz").is_file():
            n = int(np.load(out_dir / "index.npz")["pairs"].shape[0])
            logger.info(f"[{i}/{len(scenes)}] {scene_id}: cached ({n} pairs)")
            total += n
            continue
        n = build_scene(
            scene_dir,
            out_dir,
            args.frames_per_scene,
            args.min_overlap,
            args.max_overlap,
            args.max_pairs,
        )
        total += n
        logger.info(f"[{i}/{len(scenes)}] {scene_id}: {n} pairs")
    logger.success(f"{args.slice}: {total} pairs across {len(scenes)} scenes")
    return 0


if __name__ == "__main__":
    sys.exit(main())
