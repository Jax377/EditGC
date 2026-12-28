"""Fetch a MegaDepth scene SUBSET in romatch's MegadepthBuilder layout, without
the ~330 GB full-dataset route (Cornell tarball + dead d2-net mirror).

Source: the per-scene HF mirror `vctvct123/Megadepth`, which holds the d2-net
undistorted images DOWNSCALED to max-dim 800 with per-image rescaled intrinsics
(.npz: intrinsics + cam2world), plus aligned float32 depth (.exr). Verified
against DKM's canonical prep_scene_info (2026-08-17): poses are bit-identical
(cam2world inverse), intrinsics match the downscale, EXR is the depth map.

Because the mirror images are rescaled, the canonical prep_scene_info npys are
WRONG for them (MegadepthScene rescales K by the loaded image size, assuming K
matches it). This script therefore:
  1. moves the canonical prep npys to prep_scene_info_original/ (kept, plus tar);
  2. downloads selected scenes from the mirror;
  3. materializes Undistorted_SfM/{scene}/images/*.jpg and
     phoenix/S6/zl548/MegaDepth_v1/{scene}/dense*/depths/*.h5 (key "depth");
  4. writes an ADJUSTED {scene}.npy into prep_scene_info/ with the mirror's
     per-image intrinsics and pairs filtered to images that actually landed.
MegadepthBuilder then works unchanged on data/megadepth (it lists whatever npys
exist in prep_scene_info/, i.e. exactly the local subset).

Scene choice: top --top-n scenes by pair count in the selective overlap band
(>0.35, the band RoMa doubles), excluding every test/ignore scene romatch knows
(incl. the MegaDepth-1500 scenes 0015/0022 - eval hygiene).

Run (main venv):  python scripts/download_megadepth_subset.py --top-n 30
Per-scene .converted sentinels make reruns no-ops. MegaDepth is training
replay only; never in shipped pairs (DATA_LICENSES.md).
"""

from __future__ import annotations

import argparse
import os
import re
import shutil
import sys
import time
from pathlib import Path

os.environ.setdefault("OPENCV_IO_ENABLE_OPENEXR", "1")

import cv2
import h5py
import numpy as np
from loguru import logger

from gconbench.utils.paths import data_root

REPO = "vctvct123/Megadepth"
EXCLUDE = {
    "0017",
    "0004",
    "0048",
    "0013",  # DKM test
    "0015",
    "0022",  # LoFTR test = MegaDepth-1500
    "0121",
    "0133",
    "0168",
    "0178",
    "0229",
    "0349",
    "0412",
    "0430",
    "0443",
    "1001",
    "5014",
    "5015",
    "5016",  # loftr_ignore
    "0008",
    "0019",
    "0021",
    "0024",
    "0025",
    "0032",
    "0063",
    "1589",  # imc21
}
MIN_FREE_GB = 40


def rank_scenes(orig_dir: Path, top_n: int | None = None) -> list[str]:
    ranked = []
    for p in sorted(orig_dir.glob("*.npy")):
        scene = p.stem
        if scene in EXCLUDE:
            continue
        si = np.load(p, allow_pickle=True).item()
        n_sel = int((np.asarray(si["overlaps"]) > 0.35).sum())
        ranked.append((n_sel, scene))
    ranked.sort(reverse=True)
    return [s for _, s in (ranked[:top_n] if top_n else ranked)]


def mirror_completeness(api, scene: str, orig_dir: Path) -> float:
    """Fraction of the scene's usable images that exist as full jpg+exr+npz
    triplets in the mirror. The mirror's per-scene uploads are UNEVEN (some
    scenes have only exr batches); download only what can actually convert."""
    si = np.load(orig_dir / f"{scene}.npy", allow_pickle=True).item()
    n_usable = sum(1 for p in si["image_paths"] if p)
    if not n_usable:
        return 0.0
    counts = {"jpg": 0, "exr": 0, "npz": 0}
    try:
        for f in api.list_repo_tree(
            "vctvct123/Megadepth", repo_type="dataset", path_in_repo=scene, recursive=True
        ):
            ext = f.path.rsplit(".", 1)[-1]
            if ext in counts and f.path.rsplit("/", 1)[-1][: -len(ext) - 1].endswith(".jpg"):
                counts[ext] += 1
    except Exception as e:
        logger.warning(f"{scene}: tree listing failed ({e})")
        return 0.0
    return min(counts.values()) / n_usable


def free_gb(path: Path) -> float:
    return shutil.disk_usage(path).free / 1e9


MIN_PAIR_COVERAGE = 0.6  # below this the fetch was rate-limited; treat as failed


def mirror_intrinsics_to_half_integer(k: np.ndarray) -> np.ndarray:
    """Move the mirror's principal point from (W-1)/2 to W/2 (and H likewise).

    The mirror writes cx = (W-1)/2, cy = (H-1)/2 for every image (integer-index
    convention, 14,233 of 14,233 checked), while the canonical MegaDepth K has
    cx = W0/2 and romatch's get_gt_warp places array index i at coordinate i+0.5.
    Copying the mirror K verbatim shifted every replay label by 0.5 px of the
    optical centre: 0.14 px mean at 448 / 0.17 px at 560, worst pair 1.2 px
    (audit 2026-10-11). The 30 scene infos converted before that date were
    updated to account for the difference on 2026-10-12.
    """
    out = np.asarray(k, dtype=np.float64).copy()
    out[0, 2] += 0.5
    out[1, 2] += 0.5
    return out


def convert_scene(scene: str, md_root: Path, staging: Path) -> float:
    """Materialize the builder layout + adjusted npy for one downloaded scene.
    Returns the fraction of original pairs kept; writes NO npy below
    MIN_PAIR_COVERAGE (an anonymous-rate-limited snapshot_download can return a
    partial or empty file list without raising, which previously produced empty
    scene infos with sentinels)."""
    si = np.load(md_root / "prep_scene_info_original" / f"{scene}.npy", allow_pickle=True).item()
    img_dir = md_root / "Undistorted_SfM" / scene / "images"
    img_dir.mkdir(parents=True, exist_ok=True)

    # mirror files: {staging}/{scene}/{k}/{name}.{jpg|exr|npz} where name ends ".jpg"
    mirror = {}  # (dense_idx, name) -> {ext: path}
    for sub in sorted((staging / scene).iterdir()):
        if not sub.is_dir():
            continue
        for f in sub.iterdir():
            base, ext = f.name.rsplit(".", 1)
            if ext in ("jpg", "exr", "npz") and base.endswith(".jpg"):
                mirror.setdefault((sub.name, base), {})[ext] = f

    n_imgs = len(si["image_paths"])
    intrinsics = [np.asarray(k) if k is not None else None for k in si["intrinsics"]]
    converted: set[int] = set()
    for i in range(n_imgs):
        ip, dp = si["image_paths"][i], si["depth_paths"][i]
        if ip is None or dp is None:
            continue
        name = ip.rsplit("/", 1)[-1]  # e.g. X.jpg
        dense = dp.split("/dense")[1].split("/")[0]  # e.g. "0"
        files = mirror.get((dense, name))
        if not files or set(files) != {"jpg", "exr", "npz"}:
            continue
        h5_path = md_root / dp
        if not h5_path.is_file():
            depth = cv2.imread(str(files["exr"]), cv2.IMREAD_UNCHANGED)
            if depth is None:
                continue
            if depth.ndim == 3:
                depth = depth[..., 0]
            h5_path.parent.mkdir(parents=True, exist_ok=True)
            with h5py.File(h5_path, "w") as f:
                f.create_dataset(
                    "depth", data=depth.astype(np.float32), compression="gzip", compression_opts=4
                )
        dst_img = img_dir / name
        if not dst_img.is_file():
            shutil.move(str(files["jpg"]), dst_img)
        intrinsics[i] = mirror_intrinsics_to_half_integer(
            np.load(files["npz"])["intrinsics"].astype(np.float64)
        )
        converted.add(i)

    pairs = np.asarray(si["pairs"])
    overlaps = np.asarray(si["overlaps"])
    keep = np.array([a in converted and b in converted for a, b in pairs])
    coverage = float(keep.sum()) / max(len(pairs), 1)
    if coverage < MIN_PAIR_COVERAGE:
        logger.warning(
            f"{scene}: only {len(converted)}/{n_imgs} images, "
            f"{coverage:.0%} pair coverage; NOT writing scene info"
        )
        return coverage
    out = {
        "image_paths": [p if i in converted else None for i, p in enumerate(si["image_paths"])],
        "depth_paths": [p if i in converted else None for i, p in enumerate(si["depth_paths"])],
        "intrinsics": intrinsics,
        "poses": si["poses"],
        "pairs": pairs[keep],
        "overlaps": overlaps[keep],
    }
    np.save(md_root / "prep_scene_info" / f"{scene}.npy", out, allow_pickle=True)
    logger.info(
        f"{scene}: {len(converted)}/{n_imgs} images, {int(keep.sum())}/{len(pairs)} pairs kept"
    )
    return coverage


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--top-n",
        type=int,
        default=30,
        help="target number of USABLE scenes; the ranking is walked "
        "past incompletely-mirrored ones until reached",
    )
    ap.add_argument("--scenes", nargs="*", help="explicit scene ids, overrides --top-n")
    ap.add_argument(
        "--keep-staging", action="store_true", help="keep the raw mirror files after conversion"
    )
    ap.add_argument(
        "--sleep-between",
        type=int,
        default=30,
        help="seconds between scenes (anonymous HF rate limits)",
    )
    ap.add_argument(
        "--cooldown",
        type=int,
        default=600,
        help="seconds to wait after a rate-limited (low-coverage) scene",
    )
    args = ap.parse_args(argv)

    if any(not re.fullmatch(r"[0-9]{4}", s) for s in args.scenes or []):
        ap.error("--scenes expects four-digit scene IDs")
    md_root = data_root() / "megadepth"
    orig = md_root / "prep_scene_info_original"
    prep = md_root / "prep_scene_info"
    if not orig.is_dir():
        if not prep.is_dir():
            logger.error("canonical prep_scene_info missing; extract prep_scene_info.tar first")
            return 1
        prep.rename(orig)  # canonical set aside; prep/ becomes the local-subset dir
    prep.mkdir(exist_ok=True)

    from huggingface_hub import HfApi, snapshot_download

    api = HfApi()
    staging = md_root / "_mirror"
    candidates = args.scenes or rank_scenes(orig)
    target = args.top_n
    done = sum(
        1
        for s in candidates
        if (prep / f"{s}.npy").is_file()
        and (md_root / "Undistorted_SfM" / s / ".converted").is_file()
    )
    logger.info(
        f"target {target} usable scenes, {done} already converted, "
        f"{len(candidates)} candidates by rank"
    )
    failed = []
    for scene in candidates:
        if not re.fullmatch(r"[0-9]{4}", scene):
            raise ValueError(f"Unexpected scene ID {scene!r}")
        if done >= target:
            break
        sentinel = prep / f"{scene}.npy"
        marker = md_root / "Undistorted_SfM" / scene / ".converted"
        if sentinel.is_file() and marker.is_file():
            continue
        if free_gb(md_root) < MIN_FREE_GB:
            logger.error(f"free space below {MIN_FREE_GB} GB, stopping")
            return 1
        completeness = mirror_completeness(api, scene, orig)
        if completeness < MIN_PAIR_COVERAGE:
            logger.info(f"{scene}: mirror has {completeness:.0%} of usable images, skipping")
            continue
        logger.info(f"{scene}: mirror {completeness:.0%} complete, downloading")
        try:
            snapshot_download(
                repo_id=REPO, repo_type="dataset", allow_patterns=[f"{scene}/**"], local_dir=staging
            )
            coverage = convert_scene(scene, md_root, staging)
            if coverage < MIN_PAIR_COVERAGE:
                failed.append(scene)
                logger.warning(f"low coverage despite complete mirror; cooldown {args.cooldown}s")
                time.sleep(args.cooldown)
                continue
            marker.parent.mkdir(parents=True, exist_ok=True)
            marker.write_text("ok\n")
            done += 1
            if not args.keep_staging and (staging / scene).resolve().parent == staging.resolve():
                shutil.rmtree(staging / scene, ignore_errors=True)
        except Exception as e:
            logger.error(f"{scene} failed: {e}")
            failed.append(scene)
            time.sleep(args.cooldown)
        time.sleep(args.sleep_between)
    logger.info(f"usable scenes on disk: {done}/{target}")
    if failed:
        logger.error(f"failed scenes: {failed}")
        return 1
    logger.success("done")
    return 0


if __name__ == "__main__":
    sys.exit(main())
