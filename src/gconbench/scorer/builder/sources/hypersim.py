"""Hypersim renders as a scorer source: single frames, relit from their intrinsic layers.

Base: image A = the tonemapped final render of one frame, B = A, truth = identity.
Relight re-renders the frame as reflectance x (illumination x per-channel gain) +
residual, the matcher trainer's content-only relight cell (scripts/training/hypersim_pairs.py,
``_rebuild`` "relight", gains in RELIGHT_GAIN_RANGE): geometry identical by
construction. Donors are frames of another scene of the same split. Objects (for
the mask recipes) are the frame's ``semantic_instance.hdf5`` from the geometry folder.

Splits (scene ids are directory names under ``$GCONBENCH_DATA_ROOT/hypersim``; a scene
counts as present when its ``.downloaded`` marker exists):

* ``train``  the two training tranches (configs/hypersim_train_tranche{1,2}.json)
             minus the last ``VAL_PER_TRANCHE`` present scenes of each, the matcher
             trainer's rule (scripts/training/train_geowarp.py::hypersim_scene_split)
* ``val``    those last scenes of each tranche
* ``dev``    the DEV volumes (scripts/geowarp_sens_common.py DEV_VOLUMES), for
             validation and selection only; never a training split

The tranches exclude every eval volume (DEV and FINAL); the shared exclusion list is
applied on top.
"""

from __future__ import annotations

import json
from pathlib import Path

import h5py
import numpy as np

from gconbench.data.adapters._gt_io import tonemap_hdr
from gconbench.scorer.builder.core import Base, Truth
from gconbench.scorer.builder.registry import register_source
from gconbench.scorer.builder.split import excluded_scenes
from gconbench.utils import paths

_REPO = Path(__file__).resolve().parents[5]
TRANCHES = ("hypersim_train_tranche1.json", "hypersim_train_tranche2.json")
VAL_PER_TRANCHE = 3
DEV_VOLUMES = ("ai_001_", "ai_006_", "ai_011_", "ai_016_", "ai_021_")
RELIGHT_GAIN_RANGE = (0.5, 1.6)
SPLITS = ("train", "val", "dev")


def _h5(path: Path) -> np.ndarray:
    with h5py.File(path, "r") as f:
        return np.nan_to_num(np.asarray(f["dataset"], dtype=np.float32))


def _h5_ids(path: Path) -> np.ndarray:
    with h5py.File(path, "r") as f:
        return np.asarray(f["dataset"], dtype=np.int32)


def split_scenes(split: str, root: Path, cfg_dir: Path) -> list[str]:
    """Scene ids of one split, in config order (train/val) or sorted (dev)."""
    if split not in SPLITS:
        raise ValueError(f"unknown hypersim split {split!r}; known: {SPLITS}")

    def present(s: str) -> bool:
        return (root / s / ".downloaded").is_file()

    if split == "dev":
        if not root.is_dir():
            return []
        return sorted(
            p.name for p in root.iterdir() if p.name.startswith(DEV_VOLUMES) and present(p.name)
        )
    out: list[str] = []
    for name in TRANCHES:
        scenes = list(json.loads((cfg_dir / name).read_text(encoding="utf-8"))["scenes"])
        if any(s.startswith(DEV_VOLUMES) for s in scenes):
            raise ValueError(f"{name} lists a DEV-volume scene; DEV must never train")
        have = [s for s in scenes if present(s)]
        out += have[:-VAL_PER_TRANCHE] if split == "train" else have[-VAL_PER_TRANCHE:]
    return out


@register_source("hypersim")
class HypersimSource:
    dataset = "hypersim"

    def __init__(
        self,
        split: str = "train",
        data_root: Path | None = None,
        cfg_dir: Path | None = None,
        exclusions: Path | None = None,
    ) -> None:
        root = Path(data_root) if data_root is not None else paths.data_root()
        self.root = root / "hypersim"
        self.split = split
        scenes = split_scenes(split, self.root, Path(cfg_dir) if cfg_dir else _REPO / "configs")
        excl = excluded_scenes(self.dataset, exclusions)
        self.removed = [s for s in scenes if s in excl]
        self.scenes = [s for s in scenes if s not in excl]
        self._by_scene: dict[str, list[str]] = {}
        for s in self.scenes:
            items = []
            for fdir in sorted((self.root / s / "images").glob("scene_cam_*_final_hdf5")):
                cam = fdir.name[len("scene_") : -len("_final_hdf5")]
                names = {p.name for p in fdir.glob("frame.*.hdf5")}
                for p in sorted(n for n in names if n.endswith(".color.hdf5")):
                    f = p.split(".")[1]
                    layers = ("diffuse_reflectance", "diffuse_illumination", "residual")
                    if all(f"frame.{f}.{lay}.hdf5" in names for lay in layers):
                        items.append(f"{s}/{cam}/{f}")
            if items:
                self._by_scene[s] = items
        self._items = [i for s in self.scenes for i in self._by_scene.get(s, [])]

    def items(self) -> list[str]:
        return list(self._items)

    def scene_of(self, item: str) -> str:
        return item.split("/")[0]

    def _frame(self, item: str) -> tuple[Path, str]:
        scene, cam, f = item.split("/")
        return self.root / scene / "images" / f"scene_{cam}_final_hdf5", f

    def _render(self, item: str) -> np.ndarray:
        fdir, f = self._frame(item)
        return tonemap_hdr(_h5(fdir / f"frame.{f}.color.hdf5"))

    def load(self, item: str) -> Base:
        scene = self.scene_of(item)
        a = self._render(item)
        fdir, f = self._frame(item)

        def relight(rng: np.random.Generator) -> np.ndarray:
            refl = _h5(fdir / f"frame.{f}.diffuse_reflectance.hdf5")
            illum = _h5(fdir / f"frame.{f}.diffuse_illumination.hdf5")
            resid = _h5(fdir / f"frame.{f}.residual.hdf5")
            gain = rng.uniform(*RELIGHT_GAIN_RANGE, size=3).astype(np.float32)
            return tonemap_hdr(refl * (illum * gain) + resid)

        others = [s for s in self._by_scene if s != scene]

        def donor(rng: np.random.Generator) -> tuple[np.ndarray, str, str]:
            if not others:
                raise ValueError(f"no donor scene besides {scene!r} in the {self.split} split")
            d_scene = others[int(rng.integers(len(others)))]
            pool = self._by_scene[d_scene]
            d_item = pool[int(rng.integers(len(pool)))]
            return self._render(d_item), d_scene, d_item

        gdir = fdir.with_name(fdir.name.replace("_final_hdf5", "_geometry_hdf5"))
        inst = gdir / f"frame.{f}.semantic_instance.hdf5"

        return Base(
            dataset=self.dataset,
            scene=scene,
            item=item,
            image_a=a,
            image_b=a.copy(),
            truth=Truth.identity(),
            relight=relight,
            donor=donor,
            objects=(lambda: _h5_ids(inst)) if inst.is_file() else None,
        )
