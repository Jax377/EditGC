"""ScanNet++ DSLR pairs as a scorer source: real camera pairs with laser-scan depth.

Base: image A and image B are two undistorted DSLR frames of one scene at their native
1752 x 1168, the truth is depth-tested (builder/camera.py) from the aligned mesh's depth,
ray cast through the 560 x 560 grid's cell centres of each frame
(gconbench.data.scannetpp.render_depth with the intrinsics scaled per axis to that
grid, so no depth is ever resampled), and the COLMAP poses (world-to-camera, OpenCV).
Pixels in the anonymisation mask are unknown. This source supplies no
relighting, donor images or object masks. The ``camera`` recipe uses the
original pair.

Splits (scene ids from configs/scannetpp_eval_scenes.json):

* ``train``  the ``train`` scenes minus the 25 ``historical_dev`` scenes and minus
             ``VAL_SCENES``; pairs from the matcher's ScanNet++ cell index
             (``_train_cache/<scene>/index.npz`` of scripts/training/scannetpp_prep.py:
             240 evenly spaced good frames, each paired with the next 24, overlap in
             [0.25, 0.92])
* ``val``    ``VAL_SCENES``, pinned (the last three non-DEV scenes in sorted order),
             pairs as for train
* ``dev``    the 734 pairs of the ScanNet++ DEV ladder (runs/scannetpp_dev/manifest.jsonl:
             150 identity anchors and rungs at 21 to 317 px; the population of the
             real-photo threshold check); item =
             pair id. Validation and selection only, never a training split.

The shared exclusion list (scannetpp_test) is applied on top; the builder
refuses an excluded scene again on its own.
"""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image

from gconbench.scorer.builder.camera import DepthView, camera_truth
from gconbench.scorer.builder.core import Base
from gconbench.scorer.builder.registry import register_source
from gconbench.scorer.builder.split import excluded_scenes
from gconbench.scorer.grid import GRID, mask_to_grid
from gconbench.utils import paths

_REPO = Path(__file__).resolve().parents[5]
SPLITS = ("train", "val", "dev")
VAL_SCENES = ("f3d64c30f8", "f9f95681fd", "fb5a96b1a2")
CACHE_DIR = "_train_cache"  # scripts/training/scannetpp_prep.py CACHE_DIR
DEV_MANIFEST = Path("scannetpp_dev") / "manifest.jsonl"  # under the runs root


@lru_cache(maxsize=4)
def _scene(scene_dir: str):
    from gconbench.data.scannetpp import load_scene

    return load_scene(Path(scene_dir))


@lru_cache(maxsize=16)
def _view(scene_dir: str, frame: str, g: int) -> DepthView:
    """Mesh depth through the g x g cell centres of one frame, anonymised pixels invalid."""
    from gconbench.data.scannetpp import MESH_REL, anon_valid_mask, render_depth

    sc = _scene(scene_dir)
    f = {fr.name: fr for fr in sc.frames}[frame]
    k = np.asarray(sc.k, dtype=np.float64).copy()
    k[0] *= g / sc.width
    k[1] *= g / sc.height
    depth = render_depth(Path(scene_dir) / MESH_REL, k, f.t_wc, g, g)
    valid = mask_to_grid(anon_valid_mask(f.mask, sc.height, sc.width), g)
    return DepthView(depth=depth, k=k, valid=valid)


def _image(path: Path) -> np.ndarray:
    return np.array(Image.open(path).convert("RGB"))


@register_source("scannetpp")
class ScanNetPPSource:
    dataset = "scannetpp"

    def __init__(
        self,
        split: str = "train",
        data_root: Path | None = None,
        config_path: Path | None = None,
        exclusions: Path | None = None,
        val_scenes: tuple[str, ...] = VAL_SCENES,
        dev_manifest: Path | None = None,
        g: int = GRID,
    ) -> None:
        if split not in SPLITS:
            raise ValueError(f"unknown scannetpp split {split!r}; known: {SPLITS}")
        root = Path(data_root) if data_root is not None else paths.data_root()
        self.root = root / "scannetpp"
        self.split, self.g = split, int(g)
        cfg_path = config_path or _REPO / "configs" / "scannetpp_eval_scenes.json"
        cfg = json.loads(Path(cfg_path).read_text(encoding="utf-8"))
        dev = set(cfg["historical_dev"])
        if split != "dev":
            if dev & set(val_scenes):
                raise ValueError(f"val scenes {sorted(dev & set(val_scenes))} are DEV scenes")
            missing = sorted(set(val_scenes) - set(cfg["train"]))
            if missing:
                raise ValueError(f"val scenes {missing} are not train scenes")
        excl = excluded_scenes(self.dataset, exclusions)
        self._frames: dict[str, tuple[str, str, str]] = {}
        if split == "dev":
            man = Path(dev_manifest) if dev_manifest else paths.runs_root() / DEV_MANIFEST
            for line in man.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                row = json.loads(line)
                p = row["provenance"]
                if p["scene"] not in dev:
                    raise ValueError(
                        f"{man}: pair {row['pair_id']} is in {p['scene']}, not a DEV scene"
                    )
                self._frames[row["pair_id"]] = (p["scene"], p["frame_a"], p["frame_b"])
            scenes = sorted({s for s, _, _ in self._frames.values()})
        else:
            pool = [s for s in cfg["train"] if s not in dev]
            scenes = sorted(s for s in pool if (s in val_scenes) == (split == "val"))
        self.removed = [s for s in scenes if s in excl]
        self.scenes = [s for s in scenes if s not in excl]
        if split == "dev":
            self._frames = {k: v for k, v in self._frames.items() if v[0] in self.scenes}
            self._items = list(self._frames)
        else:
            self._items = []
            for s in self.scenes:
                idx = self.root / CACHE_DIR / s / "index.npz"
                if not idx.is_file():
                    continue
                with np.load(idx, allow_pickle=False) as z:
                    names = [str(n) for n in z["names"]]
                    pairs = np.asarray(z["pairs"])
                for i, j in pairs[:, :2].astype(np.int64):
                    item = f"{s}/{names[i]}/{names[j]}"
                    self._frames[item] = (s, names[i], names[j])
                    self._items.append(item)

    def items(self) -> list[str]:
        return list(self._items)

    def scene_of(self, item: str) -> str:
        return self.frames_of(item)[0]

    def frames_of(self, item: str) -> tuple[str, str, str]:
        """(scene, frame A, frame B) of an item."""
        if item in self._frames:
            return self._frames[item]
        if self.split == "dev":
            raise KeyError(f"unknown DEV pair {item!r}")
        s, a, b = item.split("/")
        return s, a, b

    def load(self, item: str) -> Base:
        scene, fa, fb = self.frames_of(item)
        if scene not in self.scenes:
            # build_example refuses an excluded scene before it loads; anything else
            # outside this split (a DEV or val scene through the train source) stops here
            raise ValueError(f"scannetpp scene {scene!r} is not in the {self.split} split")
        sdir = str(self.root / "data" / scene)
        sc = _scene(sdir)
        frames = {f.name: f for f in sc.frames}
        va, vb = _view(sdir, fa, self.g), _view(sdir, fb, self.g)
        t_ab = frames[fb].t_wc @ np.linalg.inv(frames[fa].t_wc)
        ct = camera_truth(va, vb, t_ab, self.g)
        meta = {"frame_a": fa, "frame_b": fb, **ct.fractions()}
        return Base(
            dataset=self.dataset,
            scene=scene,
            item=item,
            image_a=_image(frames[fa].image),
            image_b=_image(frames[fb].image),
            truth=ct.truth,
            meta=meta,
            arrays=ct.qc_arrays(),
        )
