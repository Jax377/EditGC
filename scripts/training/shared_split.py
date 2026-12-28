"""The shared scene split of the matcher fine-tunes and the learned scorer.

One split for both models: every
test slice is a scene list under its dataset key in configs/training_exclusions.json,
so the matcher loaders drop it through the mechanism they already use, and the
scorer's training-example builder refuses it through the same reader
(training_exclusions.load_exclusions).

Test slices are the existing held-out tiers where one exists (Hypersim FINAL
ladder half, multilum everett, scannetpp_test, RoMa's held-out MegaDepth scenes,
holicity_test). For multilum train
scenes a slice is drawn with a fixed seed (``draw_scenes``), and 200
fresh HoliCity crops come from panoramas outside holicity_test (``draw_crops``).
configs/shared_split.json records each draw's universe, seed and result, so the
draw can be redone without the data on disk; scripts/build_shared_split.py
enumerates the universes from disk and writes both files.

Self-contained (stdlib only) for the WSL training env, like training_exclusions.
Tested in tests/unit/test_shared_split.py.
"""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

SPLIT_JSON = Path(__file__).resolve().parents[2] / "configs" / "shared_split.json"
SOURCE_TAG = "shared split"  # exclusion entries of this split carry it in "source"
DRAW_SHARE = 0.05
DRAW_MIN = 10


def draw_size(n_dataset: int) -> int:
    """Scenes to draw for a test slice, the spec's "at most 5 % of scenes (at least 10
    where possible)": floor(5 %), never more; a dataset under 200 scenes, where 10
    scenes would exceed 5 %, is refused rather than silently over-drawn."""
    n = int(DRAW_SHARE * n_dataset)
    if n < DRAW_MIN:
        raise ValueError(f"5 % of {n_dataset} scenes is {n}, under the {DRAW_MIN}-scene minimum")
    return n


def _rank(seed: int, stream: str, item: str) -> str:
    """sha256 of (seed, stream, id): the draw order. Independent of the Python version
    (random.sample is not guaranteed stable across versions) and of the other ids, so
    adding a dataset or a pool member never reorders the rest."""
    return hashlib.sha256(f"{int(seed)}:{stream}:{item}".encode()).hexdigest()


def draw_scenes(pool: list[str], n: int, seed: int, stream: str) -> list[str]:
    """The n pool ids of lowest rank (a uniform draw without replacement); sorted."""
    ids = set(pool)
    if n > len(ids):
        raise ValueError(f"{stream}: cannot draw {n} of {len(ids)} scenes")
    return sorted(sorted(ids, key=lambda s: _rank(seed, stream, s))[:n])


def draw_crops(candidates: dict[str, list[str]], seed: int, stream: str) -> dict[str, str]:
    """One crop per panorama: the candidate of lowest rank."""
    out = {}
    for pano in sorted(candidates):
        crops = set(candidates[pano])
        if not crops:
            raise ValueError(f"{stream}: panorama {pano} has no candidate crop")
        out[pano] = min(crops, key=lambda c: _rank(seed, stream, c))
    return out


_HOLICITY_CROP = re.compile(r"(.+)_[HL]D_\d+_\d+")


def holicity_panorama(crop_id: str) -> str:
    """Panorama id of a HoliCity crop id ``<pano>_LD_<yaw>_<pitch>`` (or _HD_);
    panorama ids may themselves contain '_' and '-'."""
    m = _HOLICITY_CROP.fullmatch(crop_id)
    if m is None:
        raise ValueError(f"not a HoliCity crop id: {crop_id!r}")
    return m.group(1)


def load_split(path: Path | None = None) -> dict:
    return json.loads(Path(path or SPLIT_JSON).read_text(encoding="utf-8"))
