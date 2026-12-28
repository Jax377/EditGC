"""Constructed violations on the test edits, each paired with the same base without it.

For each HoliCity test edit, compare the scores with and without a
constructed change. Each recipe starts with identity correspondence on
the edited image B. It records only the change it adds. The geometry
between the original input A and B is unknown.

**Pairing.** Recipes run with ``relit=False``, so a pair's B equals the base's B outside
the violation. A crop gets the same size and the same draw (region, donor, direction)
under every editor and prompt, so editors are compared on the same violation.

**Sizes.** Each recipe's 200 crops are split evenly over its size grid (a crop's rank in
a hash of the recipe), so every size has the same count in every editor x prompt cell.

**Scenes.** Test crops are on the shared exclusion list and :class:`TestEdits` keeps the
dataset key "holicity", so ``build_example`` refuses them and they cannot reach a training
cache; it is not a registered source either. :func:`build_pair` runs the recipe itself.
Donors are other test crops, so no training panorama enters a test image.

**recolor and retexture** are content-only changes the training data never held (it has
relight and identity). They are not registered recipes, which keeps the training plans
as they are; here they are the preserved population beside relight: a with-minus-without
difference needs negatives that are differences too.
"""

from __future__ import annotations

import hashlib
import json
import math
import zlib
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image

from gconbench.schema import CanonicalPair
from gconbench.scorer.builder.core import Base, RecipeResult, Truth
from gconbench.scorer.builder.registry import get_recipe
from gconbench.scorer.builder.sources.holicity import global_relight
from gconbench.scorer.builder.split import holicity_panorama
from gconbench.scorer.builder.targets import DirectionTarget, direction_target
from gconbench.scorer.plans import HELDOUT_AREAS, HELDOUT_MOVE_REFPX, HELDOUT_PEAKS
from gconbench.utils import paths

RUN_ID = "holicity_fresh_test"
_SUFFIX = "_imag.jpg"
ANSWER_FIELDS = (
    "pair_id",
    "type",
    "size_bin",
    "violated",
    "base_pair_id",
    "local",
    "editor",
    "preset",
    "crop",
    "area_frac",
    "target_area_ab_pct",
    "target_area_ba_pct",
    "move_refpx",
    "peak_refpx",
    "shift_refpx",
    "changed_frac",
    "delta_l1",
    "base_grad",
)

LOCAL_RECIPES = ("add_rect", "add_seamless", "remove", "duplicate", "move", "stretch", "bend")
WHOLE_RECIPES = ("wp_shift", "wp_zoom", "wp_rotate", "wp_tilt")
CONTENT_RECIPES = ("relight", "recolor", "retexture")
ALL_RECIPES = (*LOCAL_RECIPES, *WHOLE_RECIPES, *CONTENT_RECIPES)

# The whole-picture ladders span each recipe's training range (recipes/whole_picture.py).
SHIFTS_REFPX = (0.5, 2.0, 8.0, 32.0)
ZOOMS = (0.0025, 0.01, 0.05)  # |s - 1|, in or out by the crop's draw
ROTATIONS_DEG = (0.25, 1.0, 3.0)
TILTS_DEG = (0.5, 2.0, 5.0)

RECOLOR_ANGLE_RANGE = (15.0, 120.0)  # |chroma rotation|, degrees
RECOLOR_SAT_RANGE = (0.7, 1.4)
RETEXTURE_SIGMA_SPACE = 7.0  # bilateral filter, px of a 512 frame
RETEXTURE_SIGMA_COLOR = 40.0


def _crc(s: str) -> int:
    return zlib.crc32(s.encode("utf-8"))


def _sig(params: dict[str, Any]) -> str:
    return json.dumps(params, sort_keys=True, separators=(",", ":"))


def crop_of(row: dict[str, Any]) -> str:
    """The HoliCity crop id of a manifest row's input."""
    name = Path(row["input"]["path"]).name
    if not name.endswith(_SUFFIX):
        raise ValueError(f"not a HoliCity crop: {row['input']['path']}")
    return name[: -len(_SUFFIX)]


def read_edits(manifest: Path) -> list[dict[str, Any]]:
    """The model edits of a generation manifest, in file order."""
    rows = []
    for line in Path(manifest).read_text(encoding="utf-8").splitlines():
        if line.strip():
            r = json.loads(line)
            if r["pair_kind"] != "model_edit":
                raise ValueError(f"{r['pair_id']}: pair_kind {r['pair_kind']!r} is not an edit")
            rows.append(r)
    return rows


# ------------------------------------------------------------ content-only (not registered)


def recolor(
    base: Base,
    rng: np.random.Generator,
    angle_deg: float | None = None,
    saturation: float | None = None,
) -> RecipeResult:
    """B with its chroma rotated and scaled in Lab; lightness is untouched and each pixel's
    new colour depends only on its old one, so no outline moves."""
    if angle_deg is None:
        m = float(rng.uniform(*RECOLOR_ANGLE_RANGE))
        angle_deg = m if rng.random() < 0.5 else -m
    if saturation is None:
        saturation = float(rng.uniform(*RECOLOR_SAT_RANGE))
    lab = cv2.cvtColor(base.image_b.astype(np.float32) / 255.0, cv2.COLOR_RGB2LAB)
    co, si = math.cos(math.radians(angle_deg)), math.sin(math.radians(angle_deg))
    a, b = lab[..., 1].copy(), lab[..., 2].copy()
    lab[..., 1] = saturation * (co * a - si * b)
    lab[..., 2] = saturation * (si * a + co * b)
    rgb = cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)
    out = np.clip(rgb * 255.0 + 0.5, 0.0, 255.0).astype(np.uint8)
    return RecipeResult(
        image_b=out,
        truth=base.truth,
        meta={"angle_deg": float(angle_deg), "saturation": float(saturation)},
    )


def retexture(
    base: Base, rng: np.random.Generator, sigma_space: float = RETEXTURE_SIGMA_SPACE
) -> RecipeResult:
    """B with its surface texture smoothed away and strong edges kept (a bilateral filter
    whose symmetric kernel moves no edge), the look of a plastic material. ``sigma_space``
    is in px of a 512 frame, so the look does not depend on the output size."""
    h, w = base.image_b.shape[:2]
    s = sigma_space * max(h, w) / 512.0
    out = cv2.bilateralFilter(base.image_b, -1, RETEXTURE_SIGMA_COLOR, s)
    return RecipeResult(
        image_b=out,
        truth=base.truth,
        meta={"sigma_space": float(sigma_space), "sigma_color": RETEXTURE_SIGMA_COLOR},
    )


_UNREGISTERED = {"recolor": recolor, "retexture": retexture}


def recipe_fn(name: str):
    return _UNREGISTERED[name] if name in _UNREGISTERED else get_recipe(name).fn


# ------------------------------------------------------------------------------- bases


@lru_cache(maxsize=256)
def _read_rgb(path: str) -> np.ndarray:
    return np.array(Image.open(path).convert("RGB"))


class TestEdits:
    """Bases from the test run. Not a registered source (module docstring)."""

    __test__ = False  # not a pytest class
    dataset = "holicity"

    def __init__(self, rows: list[dict[str, Any]], data_root: Path | None = None) -> None:
        self.root = Path(data_root) if data_root is not None else paths.data_root()
        self.rows = {r["pair_id"]: r for r in rows}
        crops: dict[str, str] = {}
        for r in rows:
            crops[crop_of(r)] = r["input"]["path"]
        self.crops = crops
        self._crop_ids = sorted(crops)

    def items(self) -> list[str]:
        return list(self.rows)

    def scene_of(self, item: str) -> str:
        return holicity_panorama(crop_of(self.rows[item]))

    def crop_image(self, crop: str) -> np.ndarray:
        return _read_rgb(str(self.root / self.crops[crop]))

    def donor_for(self, scene: str):
        pool = [c for c in self._crop_ids if holicity_panorama(c) != scene]

        def donor(rng: np.random.Generator) -> tuple[np.ndarray, str, str]:
            crop = pool[int(rng.integers(len(pool)))]
            return self.crop_image(crop), holicity_panorama(crop), crop

        return donor

    def load(self, item: str) -> Base:
        r = self.rows[item]
        scene = self.scene_of(item)
        a = self.crop_image(crop_of(r))
        b = np.array(Image.open(self.root / r["output"]["path"]).convert("RGB"))

        def relight(rng: np.random.Generator) -> np.ndarray:
            return global_relight(b, rng)

        return Base(
            dataset=self.dataset,
            scene=scene,
            item=item,
            image_a=a,
            image_b=b,
            truth=Truth.identity(),  # relative to the edit itself (module docstring)
            relight=relight,
            donor=self.donor_for(scene),
            objects=None,
        )


# -------------------------------------------------------------------------------- plan


def _pct(a: float) -> str:
    return f"{100.0 * a:g}%"


def size_grid(recipe: str) -> list[tuple[str, dict[str, Any]]]:
    """(size bin, recipe parameters) for every size of a recipe."""
    if recipe in ("add_rect", "add_seamless", "remove", "duplicate"):
        return [(_pct(a), {"area": a, "relit": False}) for a in HELDOUT_AREAS]
    if recipe == "move":
        return [
            (f"{_pct(a)} {d:g}px", {"area": a, "distance_refpx": d, "relit": False})
            for a in HELDOUT_AREAS
            for d in HELDOUT_MOVE_REFPX
        ]
    if recipe in ("stretch", "bend"):
        return [
            (f"{_pct(a)} {p:g}px", {"area": a, "peak": p, "relit": False})
            for a in HELDOUT_AREAS
            for p in HELDOUT_PEAKS
        ]
    if recipe == "wp_shift":
        return [(f"{m:g}px", {"shift": m, "relit": False}) for m in SHIFTS_REFPX]
    if recipe == "wp_zoom":
        return [(_pct(z), {"zoom": z, "relit": False}) for z in ZOOMS]
    if recipe == "wp_rotate":
        return [(f"{m:g}deg", {"angle": m, "relit": False}) for m in ROTATIONS_DEG]
    if recipe == "wp_tilt":
        return [(f"{m:g}deg", {"angle": m, "relit": False}) for m in TILTS_DEG]
    if recipe in CONTENT_RECIPES:
        return [("", {})]
    raise KeyError(f"no size grid for recipe {recipe!r}")


def _crop_sizes(crops: list[str], recipe: str, seed: int) -> dict[str, tuple[str, dict[str, Any]]]:
    """Each crop's size for a recipe: an even split in the order of a recipe-seeded hash."""
    grid = size_grid(recipe)
    order = sorted(crops, key=lambda c: hashlib.sha256(f"{seed}/{recipe}/{c}".encode()).digest())
    return {c: grid[i % len(grid)] for i, c in enumerate(order)}


def pair_id_of(base_pair_id: str, recipe: str, seed: int, params: dict[str, Any]) -> str:
    key = f"constructed/{base_pair_id}/{recipe}/{seed}/{_sig(params)}"
    return hashlib.sha1(key.encode("utf-8")).hexdigest()[:16]


def constructed_plan(rows: list[dict[str, Any]], seed: int = 0) -> list[dict[str, Any]]:
    """One entry per test edit x recipe: the with-minus-without pairs."""
    crops = sorted({crop_of(r) for r in rows})
    sizes = {recipe: _crop_sizes(crops, recipe, seed) for recipe in ALL_RECIPES}
    plan = []
    for r in sorted(rows, key=lambda x: x["pair_id"]):
        crop = crop_of(r)
        for recipe in ALL_RECIPES:
            bin_, params = sizes[recipe][crop]
            plan.append(
                {
                    "pair_id": pair_id_of(r["pair_id"], recipe, seed, params),
                    "base_pair_id": r["pair_id"],
                    "crop": crop,
                    "recipe": recipe,
                    "seed": seed,
                    "size_bin": bin_,
                    "params": dict(params),
                }
            )
    return plan


def _concrete(recipe: str, params: dict[str, Any], rng: np.random.Generator) -> dict[str, Any]:
    """The recipe's own arguments: a whole-picture ladder step gets its drawn sign here."""
    out = dict(params)
    if recipe == "wp_zoom":
        z = out.pop("zoom")
        out["scale"] = 1.0 + z if rng.random() < 0.5 else 1.0 - z
    elif recipe in ("wp_rotate", "wp_tilt"):
        m = out.pop("angle")
        out["angle_deg"] = m if rng.random() < 0.5 else -m
    return out


# ------------------------------------------------------------------------------- build


@dataclass(frozen=True)
class Built:
    image_b: np.ndarray
    target_ab: DirectionTarget
    target_ba: DirectionTarget
    answer: dict[str, Any]
    meta: dict[str, Any]


def _change_stats(before: np.ndarray, after: np.ndarray) -> tuple[float, float, float]:
    """Fraction of pixels that differ, their mean absolute RGB change (0..1), and the mean
    gradient of the base there (grey levels): whether the region held any outline at all,
    since erasing blank sky moves none."""
    changed = (before != after).any(axis=-1)
    if not changed.any():
        return 0.0, 0.0, 0.0
    delta = np.abs(after.astype(np.float32) - before.astype(np.float32))[changed].mean() / 255.0
    grey = cv2.cvtColor(before, cv2.COLOR_RGB2GRAY).astype(np.float32)
    grad = np.hypot(cv2.Sobel(grey, cv2.CV_32F, 1, 0), cv2.Sobel(grey, cv2.CV_32F, 0, 1))
    return float(changed.mean()), float(delta), float(grad[changed].mean())


def build_pair(source: TestEdits, entry: dict[str, Any]) -> Built:
    """One entry of :func:`constructed_plan`: the image and its exact answer."""
    recipe = entry["recipe"]
    base = source.load(entry["base_pair_id"])
    rng = np.random.default_rng(
        [entry["seed"], _crc(entry["crop"]), _crc(recipe), _crc(_sig(entry["params"]))]
    )
    res = recipe_fn(recipe)(base, rng, **_concrete(recipe, entry["params"], rng))
    if res.image_b.shape != base.image_b.shape:
        raise ValueError(f"{entry['pair_id']}: {recipe} changed the canvas")
    t_ab = direction_target(res.truth.match_ab, res.truth.unknown_ab)
    t_ba = direction_target(res.truth.match_ba, res.truth.unknown_ba)
    changed, delta, grad = _change_stats(base.image_b, res.image_b)
    row = source.rows[entry["base_pair_id"]]
    meta = dict(res.meta)
    answer = {
        "pair_id": entry["pair_id"],
        "type": recipe,
        "size_bin": entry["size_bin"],
        "violated": int(recipe not in CONTENT_RECIPES),
        "base_pair_id": entry["base_pair_id"],
        "local": int(recipe in LOCAL_RECIPES),
        "editor": row["provenance"]["provider_id"],
        "preset": row["provenance"]["preset_name"],
        "crop": entry["crop"],
        "area_frac": meta.get("area_frac", ""),
        "target_area_ab_pct": 100.0 * float(t_ab.violated.mean()),
        "target_area_ba_pct": 100.0 * float(t_ba.violated.mean()),
        "move_refpx": meta.get("move_refpx", ""),
        "peak_refpx": meta.get("peak_refpx", ""),
        "shift_refpx": meta.get("shift_refpx", ""),
        "changed_frac": changed,
        "delta_l1": delta,
        "base_grad": grad,
    }
    return Built(res.image_b, t_ab, t_ba, answer, meta)


def manifest_row(
    base_row: dict[str, Any], entry: dict[str, Any], out_path: str, sha256: str, h: int, w: int
) -> dict[str, Any]:
    """The pair's CanonicalPair row: the base's input and licence (donors are test crops of
    the same source), the constructed output, no geometry ground truth. The kind
    stays ``model_edit``; ``constructed_recipe`` in the provenance tells the two apart."""
    prov = dict(base_row["provenance"])
    prov.update(
        generation_run_id=f"{RUN_ID}/constructed",
        base_pair_id=entry["base_pair_id"],
        constructed_recipe=entry["recipe"],
        constructed_size_bin=entry["size_bin"],
        constructed_seed=str(entry["seed"]),
    )
    pair = CanonicalPair.model_validate(
        {
            "pair_id": entry["pair_id"],
            "source_id": base_row["source_id"],
            "source_version": base_row["source_version"],
            "pair_kind": "model_edit",
            "input": base_row["input"],
            "output": {
                "path": out_path,
                "sha256": sha256,
                "height": h,
                "width": w,
                "channels": 3,
                "colorspace": "sRGB",
            },
            "geometry": base_row["geometry"],
            "license": base_row["license"],
            "provenance": prov,
        }
    )
    return json.loads(pair.model_dump_json())
