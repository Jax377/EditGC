"""HoliCity crops as a scorer source: real outdoor photos, single frames.

Base: image A = one 512 x 512 perspective crop (``*_imag.jpg``), B = A, truth = the
identity. HoliCity has one capture per panorama, so there is no real second lighting;
relight is a global photometric change instead (exposure and white balance): the
image is taken to linear light with gamma ``GAMMA``, each channel is multiplied by a
gain drawn from ``RELIGHT_GAIN_RANGE`` (the Hypersim source's range), clipped, and
taken back. Geometry is identical by construction, so outdoors, too, the zero-target
pairs are not only exact copies of A, and violations sit on a changed B half the
time. Donors are crops of another panorama
of the same split. No object masks: the mask recipes use their ellipse region.

The scene is the panorama (``shared_split.holicity_panorama``), as on the shared
exclusion list, so every crop of a test panorama (holicity_test and the 200 fresh
test-edit panoramas) is out. All crops with an image on disk count, of any
capture date; ground-truth depth is not needed for a single frame.

Splits: HoliCity has no DEV slice, so the scorer's validation takes the
panoramas whose sha256 of ``"holicity_val/<panorama>"`` is 0 modulo ``VAL_MOD``
(about 2.5 %); it depends on the panorama alone, so data fetched later does not move
it. ``train`` is every other allowed panorama.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
from PIL import Image

from gconbench.scorer.builder.core import Base, Truth
from gconbench.scorer.builder.registry import register_source
from gconbench.scorer.builder.split import excluded_scenes, holicity_panorama
from gconbench.utils import paths

VAL_MOD = 40
RELIGHT_GAIN_RANGE = (0.5, 1.6)  # == sources/hypersim.py
GAMMA = 2.2  # == _gt_io.tonemap_hdr
SPLITS = ("train", "val")
_SUFFIX = "_imag.jpg"
_IMAGES = Path("holicity") / "perspective" / "image-v1" / "image-v1"


def is_val(panorama: str) -> bool:
    h = hashlib.sha256(f"holicity_val/{panorama}".encode()).hexdigest()
    return int(h, 16) % VAL_MOD == 0


def global_relight(
    img: np.ndarray,
    rng: np.random.Generator,
    gain_range: tuple[float, float] = RELIGHT_GAIN_RANGE,
) -> np.ndarray:
    """``img`` under a global photometric change (module docstring): per-channel gain in
    linear light. Every pixel's new value depends only on its old one, so no outline moves."""
    gain = rng.uniform(*gain_range, size=3).astype(np.float32)
    lin = (img.astype(np.float32) / 255.0) ** GAMMA
    out = np.clip(lin * gain, 0.0, 1.0) ** (1.0 / GAMMA)
    return np.clip(out * 255.0 + 0.5, 0.0, 255.0).astype(np.uint8)


@register_source("holicity")
class HoliCitySource:
    dataset = "holicity"

    def __init__(
        self, split: str = "train", data_root: Path | None = None, exclusions: Path | None = None
    ) -> None:
        if split not in SPLITS:
            raise ValueError(f"unknown holicity split {split!r}; known: {SPLITS} (no DEV slice)")
        root = Path(data_root) if data_root is not None else paths.data_root()
        self.root = root / _IMAGES
        self.split = split
        files: dict[str, Path] = {}
        for p in sorted(self.root.glob(f"*/*{_SUFFIX}")) if self.root.is_dir() else []:
            files.setdefault(p.name[: -len(_SUFFIX)], p)
        by_pano: dict[str, list[str]] = {}
        for c in sorted(files):
            pano = holicity_panorama(c)
            if is_val(pano) == (split == "val"):
                by_pano.setdefault(pano, []).append(c)
        excl = excluded_scenes(self.dataset, exclusions)
        self.removed = sorted(p for p in by_pano if p in excl)
        self._files = files
        self._by_pano = {p: cs for p, cs in by_pano.items() if p not in excl}
        self.scenes = sorted(self._by_pano)

    def items(self) -> list[str]:
        return [c for p in self.scenes for c in self._by_pano[p]]

    def scene_of(self, item: str) -> str:
        return holicity_panorama(item)

    def _image(self, crop: str) -> np.ndarray:
        return np.array(Image.open(self._files[crop]).convert("RGB"))  # writable

    def load(self, item: str) -> Base:
        scene = self.scene_of(item)
        if scene not in self._by_pano:
            # build_example refuses an excluded panorama before it loads; a panorama of
            # the other split stops here
            raise ValueError(f"holicity panorama {scene!r} is not in the {self.split} split")
        a = self._image(item)

        def relight(rng: np.random.Generator) -> np.ndarray:
            return global_relight(a, rng)

        donors = [p for p in self.scenes if p != scene]

        def donor(rng: np.random.Generator) -> tuple[np.ndarray, str, str]:
            if not donors:
                raise ValueError(f"no donor panorama besides {scene!r} in the {self.split} split")
            d_pano = donors[int(rng.integers(len(donors)))]
            pool = self._by_pano[d_pano]
            d_crop = pool[int(rng.integers(len(pool)))]
            return self._image(d_crop), d_pano, d_crop

        return Base(
            dataset=self.dataset,
            scene=scene,
            item=item,
            image_a=a,
            image_b=a.copy(),
            truth=Truth.identity(),
            relight=relight,
            donor=donor,
            objects=None,
        )
