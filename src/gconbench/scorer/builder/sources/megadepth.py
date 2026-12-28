"""MegaDepth pairs as a scorer source: real outdoor camera pairs with MVS depth.

Base: image A and image B are two photos of one landmark at the size the local mirror
stores them (e.g. 800 x 600 or 600 x 921), the truth is depth-tested (builder/camera.py) from
both frames' MVS depth maps at that same size (``dense0/depths/*.h5``, 0 = no depth:
sky, transient objects and MVS holes are unknown), read by nearest pixel, never
resized (the depth-resize blend of romatch's loader does not arise), with the scene
info's intrinsics and world-to-camera poses (``prep_scene_info/<scene>.npy``, romatch's
format; principal point at W/2, H/2 since the 2026-10-12 fix, the convention of
builder/camera.py). The source cannot relight, has no donors and no object masks.

Scenes are the stems of ``prep_scene_info/*.npy`` (the local pool, 30 scenes when this
was written); pairs are the scene info's own pairs with both files on disk and overlap
in ``OVERLAP`` (romatch's validation band), at most ``MAX_PAIRS_PER_SCENE`` per scene,
taken in the order of a hash of their ids so the choice does not depend on numpy.

Splits: ``val`` = ``VAL_SCENES``, pinned (the matcher trainer's MD_VAL = 2 last pool
scenes, scripts/training/train_geowarp.py ``build_megadepth``); ``train`` = every other
pool scene. MegaDepth has no DEV slice. The shared exclusion list (RoMa's own held-out
tier) is applied on top; the builder refuses an excluded scene again.
"""

from __future__ import annotations

import zlib
from functools import lru_cache
from pathlib import Path

import h5py
import numpy as np
from PIL import Image

from gconbench.scorer.builder.camera import DepthView, camera_truth
from gconbench.scorer.builder.core import Base
from gconbench.scorer.builder.registry import register_source
from gconbench.scorer.builder.split import excluded_scenes
from gconbench.scorer.grid import GRID
from gconbench.utils import paths

SPLITS = ("train", "val")
VAL_SCENES = ("5006", "5010")
OVERLAP = (0.35, 1.0)
MAX_PAIRS_PER_SCENE = 500
INFO_DIR = "prep_scene_info"


@lru_cache(maxsize=4)
def _info(path: str) -> dict:
    return np.load(path, allow_pickle=True).item()


def _depth(path: Path) -> np.ndarray:
    with h5py.File(path, "r") as f:
        return np.asarray(f["depth"], dtype=np.float32)


def _image(path: Path) -> np.ndarray:
    return np.array(Image.open(path).convert("RGB"))


def scene_pairs(
    info: dict, root: Path, scene: str, overlap=OVERLAP, cap=MAX_PAIRS_PER_SCENE
) -> list[tuple[int, int]]:
    """The scene info's pairs with both images and depths on disk and overlap in
    ``overlap``, at most ``cap`` by hash order, returned sorted."""
    ims, dps = info["image_paths"], info["depth_paths"]
    have = np.array(
        [
            ims[i] is not None and (root / ims[i]).is_file() and (root / dps[i]).is_file()
            for i in range(len(ims))
        ],
        dtype=bool,
    )
    pairs = np.asarray(info["pairs"], dtype=np.int64)
    ov = np.asarray(info["overlaps"], dtype=np.float64)
    keep = have[pairs[:, 0]] & have[pairs[:, 1]] & (ov >= overlap[0]) & (ov <= overlap[1])
    cand = [(int(i), int(j)) for i, j in pairs[keep]]
    cand.sort(key=lambda p: zlib.crc32(f"{scene}/{p[0]}/{p[1]}".encode()))
    return sorted(cand[:cap])


@register_source("megadepth")
class MegaDepthSource:
    dataset = "megadepth"

    def __init__(
        self,
        split: str = "train",
        data_root: Path | None = None,
        exclusions: Path | None = None,
        val_scenes: tuple[str, ...] = VAL_SCENES,
        overlap: tuple[float, float] = OVERLAP,
        max_pairs: int = MAX_PAIRS_PER_SCENE,
        g: int = GRID,
    ) -> None:
        if split not in SPLITS:
            raise ValueError(f"unknown megadepth split {split!r}; known: {SPLITS}")
        root = Path(data_root) if data_root is not None else paths.data_root()
        self.root = root / "megadepth"
        self.split, self.g = split, int(g)
        info_dir = self.root / INFO_DIR
        pool = sorted(p.stem for p in info_dir.glob("*.npy")) if info_dir.is_dir() else []
        scenes = [s for s in pool if (s in val_scenes) == (split == "val")]
        excl = excluded_scenes(self.dataset, exclusions)
        self.removed = [s for s in scenes if s in excl]
        self.scenes = [s for s in scenes if s not in excl]
        self._items = []
        for s in self.scenes:
            info = _info(str(info_dir / f"{s}.npy"))
            self._items += [
                f"{s}/{i}/{j}" for i, j in scene_pairs(info, self.root, s, overlap, max_pairs)
            ]

    def items(self) -> list[str]:
        return list(self._items)

    def scene_of(self, item: str) -> str:
        return item.split("/")[0]

    def load(self, item: str) -> Base:
        scene, ia, ib = item.split("/")
        if scene not in self.scenes:
            # build_example refuses an excluded scene before it loads; anything else
            # outside this split (a val scene through the train source) stops here
            raise ValueError(f"megadepth scene {scene!r} is not in the {self.split} split")
        info = _info(str(self.root / INFO_DIR / f"{scene}.npy"))
        views, images = [], []
        for i in (int(ia), int(ib)):
            img = _image(self.root / info["image_paths"][i])
            depth = _depth(self.root / info["depth_paths"][i])
            k = np.asarray(info["intrinsics"][i], dtype=np.float64).copy()
            h, w = img.shape[:2]
            hd, wd = depth.shape
            k[0] *= wd / w  # the intrinsics are the image's; the depth grid may differ
            k[1] *= hd / h
            views.append(DepthView(depth=depth, k=k))
            images.append(img)
        poses = info["poses"]
        t_ab = np.asarray(poses[int(ib)], dtype=np.float64) @ np.linalg.inv(
            np.asarray(poses[int(ia)], dtype=np.float64)
        )
        ct = camera_truth(views[0], views[1], t_ab, self.g)
        meta = {"frame_a": info["image_paths"][int(ia)], "frame_b": info["image_paths"][int(ib)]}
        return Base(
            dataset=self.dataset,
            scene=scene,
            item=item,
            image_a=images[0],
            image_b=images[1],
            truth=ct.truth,
            meta={**meta, **ct.fractions()},
            arrays=ct.qc_arrays(),
        )
