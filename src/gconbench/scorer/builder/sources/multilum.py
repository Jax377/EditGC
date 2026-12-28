"""Multilum tripod sets as a scorer source: real photos, one camera, 25 lightings per scene.

Base: image A and image B are two different illuminations of one scene (the camera is
on a tripod, so the truth is the identity; the 5 train scenes whose camera drifts are
on the shared exclusion list, ground-truth audit 2026-10-11). The ``identity`` recipe
on this source is therefore a real tripod relight, a preserved pair with an all-zero
target, and every violation recipe starts from a B under other real lighting. Relight
draws a further illumination of the scene (never A's own); donors are illuminations
of another scene of the same split. Multilum has no object masks, so the mask
recipes use their ellipse region.

Images are the ``dir_<k>_mip2.jpg`` files (1500 x 1000) at their native size, as the
DEV tripod relights are read.

Splits (scene ids are directory names under ``$GCONBENCH_DATA_ROOT/multilum/train``),
the matcher trainer's rule (scripts/training/train_geowarp.py: ``mm_all =
list_train_scenes(...)``, ``mm_all[:-MM_VAL]`` / ``mm_all[-MM_VAL:]``):

* ``train``  every scene dir minus the ``14n_*`` DEV building, minus the last
             ``VAL_SCENES``
* ``val``    those last scenes
* ``dev``    the ``14n_*`` building (the DEV tripod relights, runs/multilum_test seed
             inputs); validation and selection only, never a training split

The shared exclusion list (the 46 drawn test scenes and the 5 drift scenes) is applied
after the val split, as the trainer's cells do, so the val split does not move.
``everett_*`` is the multilum TEST split and must not appear under train/.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image

from gconbench.scorer.builder.core import Base, Truth
from gconbench.scorer.builder.registry import register_source
from gconbench.scorer.builder.split import excluded_scenes
from gconbench.utils import paths

DEV_PREFIX = "14n_"  # scripts/training/extra_cells.py DEV_SCENE_PREFIX
VAL_SCENES = 30  # scripts/training/train_geowarp.py MM_VAL
TEST_PREFIX = "everett_"
SPLITS = ("train", "val", "dev")
_SUFFIX = "_mip2.jpg"


def split_scenes(split: str, root: Path) -> list[str]:
    """Scene ids of one split, sorted."""
    if split not in SPLITS:
        raise ValueError(f"unknown multilum split {split!r}; known: {SPLITS}")
    dirs = sorted(p.name for p in root.iterdir() if p.is_dir()) if root.is_dir() else []
    if any(s.startswith(TEST_PREFIX) for s in dirs):
        raise ValueError(f"{TEST_PREFIX}* (TEST split) found under {root}")
    if split == "dev":
        return [s for s in dirs if s.startswith(DEV_PREFIX)]
    trainable = [s for s in dirs if not s.startswith(DEV_PREFIX)]
    return trainable[:-VAL_SCENES] if split == "train" else trainable[-VAL_SCENES:]


def _load(path: Path) -> np.ndarray:
    return np.array(Image.open(path).convert("RGB"))  # writable


@register_source("multilum")
class MultilumSource:
    dataset = "multilum"

    def __init__(
        self, split: str = "train", data_root: Path | None = None, exclusions: Path | None = None
    ) -> None:
        root = Path(data_root) if data_root is not None else paths.data_root()
        self.root = root / "multilum" / "train"
        self.split = split
        scenes = split_scenes(split, self.root)
        excl = excluded_scenes(self.dataset, exclusions)
        self.removed = [s for s in scenes if s in excl]
        self.illums: dict[str, list[str]] = {}
        for s in scenes:
            if s in excl:
                continue
            names = sorted(p.name[: -len(_SUFFIX)] for p in (self.root / s).glob(f"dir_*{_SUFFIX}"))
            if len(names) >= 2:  # a pair needs two lightings
                self.illums[s] = names
        self.scenes = [s for s in scenes if s in self.illums]

    def items(self) -> list[str]:
        """Every ordered pair (A's illumination, B's illumination) of every scene."""
        return [
            f"{s}/{a}/{b}"
            for s in self.scenes
            for a in self.illums[s]
            for b in self.illums[s]
            if a != b
        ]

    def scene_of(self, item: str) -> str:
        return item.split("/")[0]

    def _image(self, scene: str, illum: str) -> np.ndarray:
        return _load(self.root / scene / f"{illum}{_SUFFIX}")

    def load(self, item: str) -> Base:
        scene, ia, ib = item.split("/")
        if scene not in self.illums:
            # build_example refuses an excluded scene before it loads; anything else
            # outside this split (a DEV or val scene through the train source) stops here
            raise ValueError(f"multilum scene {scene!r} is not in the {self.split} split")
        if ia == ib:
            raise ValueError(f"multilum item {item!r}: A and B must be different illuminations")
        a, b = self._image(scene, ia), self._image(scene, ib)
        others = [n for n in self.illums[scene] if n != ia]

        def relight(rng: np.random.Generator) -> np.ndarray:
            return self._image(scene, others[int(rng.integers(len(others)))])

        donors = [s for s in self.scenes if s != scene]

        def donor(rng: np.random.Generator) -> tuple[np.ndarray, str, str]:
            if not donors:
                raise ValueError(f"no donor scene besides {scene!r} in the {self.split} split")
            d_scene = donors[int(rng.integers(len(donors)))]
            pool = self.illums[d_scene]
            d_illum = pool[int(rng.integers(len(pool)))]
            return self._image(d_scene, d_illum), d_scene, f"{d_scene}/{d_illum}"

        return Base(
            dataset=self.dataset,
            scene=scene,
            item=item,
            image_a=a,
            image_b=b,
            truth=Truth.identity(),
            relight=relight,
            donor=donor,
            objects=None,
        )
