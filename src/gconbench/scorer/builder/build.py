"""build_example: one source item x one recipe -> one :class:`Example` with targets."""

from __future__ import annotations

import hashlib
import json
import zlib
from pathlib import Path
from typing import Any

import numpy as np

from gconbench.scorer.builder.core import Example, Source
from gconbench.scorer.builder.registry import get_recipe
from gconbench.scorer.builder.split import check_scene_allowed
from gconbench.scorer.builder.targets import direction_target

MEASURED_BANDS = ("no_loss", "preserved")


def _crc(s: str) -> int:
    return zlib.crc32(s.encode("utf-8"))


def _params_sig(params: dict[str, Any]) -> str:
    return json.dumps(params, sort_keys=True, separators=(",", ":"))


def example_key(dataset: str, item: str, recipe: str, seed: int, params: dict[str, Any]) -> str:
    return f"{dataset}/{item}/{recipe}/{seed}/{_params_sig(params)}"


def file_stem(key: str, recipe: str) -> str:
    """Filesystem-safe, stable stem of an example key."""
    return f"{recipe}-{hashlib.sha1(key.encode('utf-8')).hexdigest()[:16]}"


def build_example(
    source: Source,
    item: str,
    recipe: str,
    seed: int = 0,
    params: dict[str, Any] | None = None,
    exclusions: Path | None = None,
    measured_band: str = "no_loss",
) -> Example:
    """Build one example deterministically from (source, item, recipe, seed, params).

    Refuses an item whose scene, or whose donor's scene, is on the shared exclusion
    list (``exclusions`` overrides the path in tests). For measured camera
    pairs, ``measured_band`` sets the treatment of residuals in (0, 0.25)
    ref-px to "no_loss" or "preserved". For constructed pairs, cells in
    that band always carry no loss.
    """
    if measured_band not in MEASURED_BANDS:
        raise ValueError(f"measured_band must be one of {MEASURED_BANDS}, not {measured_band!r}")
    params = dict(params or {})
    spec = get_recipe(recipe)
    scene = source.scene_of(item)
    check_scene_allowed(source.dataset, scene, exclusions)
    base = source.load(item)
    key = example_key(source.dataset, item, recipe, seed, params)
    rng = np.random.default_rng(
        [seed, _crc(source.dataset), _crc(item), _crc(recipe), _crc(_params_sig(params))]
    )
    res = spec.fn(base, rng, **params)
    donor_scene = res.meta.get("donor_scene")
    if donor_scene is not None:
        check_scene_allowed(source.dataset, donor_scene, exclusions)
    t = res.truth
    band_preserved = t.measured and measured_band == "preserved"
    return Example(
        key=key,
        dataset=source.dataset,
        scene=scene,
        item=item,
        recipe=recipe,
        # the twin of a composed pair is drawn by the pair's recipe but holds no violation:
        # the readers split positives from negatives by this field
        violation=None if res.meta.get("twin") is True else spec.violation,
        seed=seed,
        image_a=base.image_a,
        image_b=res.image_b,
        truth=t,
        target_ab=direction_target(t.match_ab, t.unknown_ab, band_preserved=band_preserved),
        target_ba=direction_target(t.match_ba, t.unknown_ba, band_preserved=band_preserved),
        meta=dict(res.meta),
        meta_arrays=dict(res.arrays),
    )
