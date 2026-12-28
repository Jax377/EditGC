"""Which examples a cache holds: training draws and the held-out evaluation set.

A plan is a list of entries ``{"item", "recipe", "seed", "params"}``; the builder turns
each into one example deterministically, so a plan plus the code is the cache's full
specification (scripts/scorer_build_cache.py writes it next to the cache).
"""

from __future__ import annotations

import json
import zlib
from typing import Any

import numpy as np

from gconbench.scorer.builder.core import Source

HELDOUT_AREAS = (
    0.005,
    0.02,
    0.05,
    0.10,
    0.20,
)  # area bins of the T3 instrument (geowarp_sens_spikes.py AREAS)
HELDOUT_ADD_RECIPES = ("add_rect", "add_seamless")
HELDOUT_MASK_RECIPES = ("remove", "duplicate", "move")
HELDOUT_MOVE_REFPX = (2.0, 8.0, 32.0)  # move distances of the held-out set, ref-px


# Training draws on the real-photo sources, every recipe so far. On multilum
# the identity recipe is a real tripod relight (A and B two lightings of one scene),
# the preserved population that teaches the lighting-proof floor, so it carries the
# largest share; the violations sit on a B under other real lighting. HoliCity has one
# capture per panorama: its identity is B = A and its relight a global photometric
# change (sources/holicity.py).
_REAL_VIOLATIONS = ("add_rect", "add_seamless", "remove", "duplicate", "move", "stretch", "bend")
_REAL_WHOLE_PICTURE = ("wp_shift", "wp_zoom", "wp_rotate", "wp_tilt")
REAL_TRAIN_COUNTS = {
    "multilum": {
        "identity": 2000,
        "relight": 400,
        **{r: 400 for r in _REAL_VIOLATIONS},
        **{r: 150 for r in _REAL_WHOLE_PICTURE},
    },
    "holicity": {
        "identity": 400,
        "relight": 600,
        **{r: 400 for r in _REAL_VIOLATIONS},
        **{r: 150 for r in _REAL_WHOLE_PICTURE},
    },
}


# Recipe R2, training draws on a content-mix source
# (builder/sources/content_mix.py), per wrapped source. Its relight recipe is a
# content-only pair of a drawn chain (relight, recolor, retexture); the violations and the
# whole-picture moves start from the changed B. No identity: an unchanged B is in the
# plans above.
CONTENT_TRAIN_COUNTS = {
    "relight": 1200,
    **{r: 200 for r in _REAL_VIOLATIONS},
    **{r: 75 for r in _REAL_WHOLE_PICTURE},
}


# Recipe R1, more real tripod relights. On multilum the identity recipe is a
# pair of two lightings of one scene with an all-zero target (sources/multilum.py); the
# plan above holds 2,000 of them from 881 scenes.
REAL_RELIGHT_COUNTS = {"multilum": {"identity": 8000}}


# Composed recipes (builder/recipes/composed.py), a local violation followed by a
# whole-picture move. No pair of the plans above composes the two (every wp_* target is
# empty), and a head trained on them reads nothing local in a frame that also moved.
COMPOSED_KINDS = ("shift", "zoom", "rotate", "tilt")  # composed.WP_KINDS
COMPOSED_RECIPES = tuple(f"{r}+{k}" for r in sorted(_REAL_VIOLATIONS) for k in COMPOSED_KINDS)
COMPOSED_TRAIN_COUNTS = {
    "hypersim": {r: 100 for r in COMPOSED_RECIPES},
    "multilum": {r: 50 for r in COMPOSED_RECIPES},
    "holicity": {r: 50 for r in COMPOSED_RECIPES},
}
# The DEV population of the composed recipes: this many composed pairs per source, each
# followed by its wp-only twin (same frame, same move, no violation), on the split that is
# validation and selection only. HoliCity has no DEV slice (sources/holicity.py): its
# validation panoramas stand in.
DEV_COMPOSED_COUNTS = {"hypersim": 420, "multilum": 210, "holicity": 210}
DEV_COMPOSED_SPLITS = {"hypersim": "dev", "multilum": "dev", "holicity": "val"}


def _by_scene(source: Source) -> dict[str, list[str]]:
    out: dict[str, list[str]] = {}
    for it in source.items():
        out.setdefault(source.scene_of(it), []).append(it)
    return out


def train_plan(source: Source, counts: dict[str, int], seed: int = 0) -> list[dict[str, Any]]:
    """``counts[recipe]`` draws per recipe: a scene uniformly, then one of its frames;
    every construction parameter is left to the recipe's own random draw."""
    groups = _by_scene(source)
    scenes = sorted(groups)
    if not scenes:
        raise ValueError("the source has no items")
    rng = np.random.default_rng(seed)
    plan = []
    for recipe in sorted(counts):
        for k in range(counts[recipe]):
            s = scenes[int(rng.integers(len(scenes)))]
            item = groups[s][int(rng.integers(len(groups[s])))]
            plan.append(
                {"item": item, "recipe": recipe, "seed": seed * 1_000_003 + k, "params": {}}
            )
    return plan


def content_plan(source: Source, counts: dict[str, int], seed: int = 0) -> list[dict[str, Any]]:
    """:func:`train_plan` on a content-mix source, with every recipe but the content-only
    one pinned to the changed B (``relit=True``; left out, a recipe relights with p = 0.5)."""
    plan = train_plan(source, counts, seed=seed)
    for e in plan:
        if e["recipe"] != "relight":
            e["params"] = {"relit": True}
    return plan


def heldout_plan(
    source: Source,
    frames_per_scene: int = 6,
    areas: tuple[float, ...] = HELDOUT_AREAS,
    seed: int = 0,
    recipes: tuple[str, ...] = HELDOUT_ADD_RECIPES,
    move_distances: tuple[float, ...] = HELDOUT_MOVE_REFPX,
) -> list[dict[str, Any]]:
    """Per held-out frame: a relight twin, an identity twin, and every recipe of
    ``recipes`` at every area on the plain and on the relit B (``move`` additionally
    at every distance of ``move_distances``). The relit positives share the twin's
    lighting (same ``relight_seed``), so they differ from it only inside the region.
    Frames and twins depend only on the source and ``seed``, so plans with other
    ``recipes`` share them exactly (same cache stems)."""
    groups = _by_scene(source)
    rng = np.random.default_rng(seed)
    plan = []
    for s in sorted(groups):
        frames = groups[s]
        pick = rng.choice(len(frames), size=min(frames_per_scene, len(frames)), replace=False)
        for i in sorted(int(p) for p in pick):
            item = frames[i]
            rs = zlib.crc32(f"{seed}/{item}/relight".encode()) & 0x7FFFFFFF
            plan.append(
                {"item": item, "recipe": "relight", "seed": seed, "params": {"relight_seed": rs}}
            )
            plan.append({"item": item, "recipe": "identity", "seed": seed, "params": {}})
            for recipe in recipes:
                extra = (
                    [{"distance_refpx": d} for d in move_distances] if recipe == "move" else [{}]
                )
                for area in areas:
                    for ext in extra:
                        for relit in (False, True):
                            params = {"area": area, **ext, "relit": relit, "relight_seed": rs}
                            plan.append(
                                {"item": item, "recipe": recipe, "seed": seed, "params": params}
                            )
    return plan


HELDOUT_LOCAL_FIELDS = ("stretch", "bend")
HELDOUT_PEAKS = (4.0, 16.0)  # ref-px push of the local fields
# one pinned transform per whole-picture recipe, each a few ref-px to tens of ref-px
HELDOUT_WHOLE_PICTURE = (
    ("wp_shift", {"shift": 16.0}),
    ("wp_zoom", {"scale": 1.05}),
    ("wp_rotate", {"angle_deg": 3.0}),
    ("wp_tilt", {"angle_deg": 5.0}),
)


def heldout_displacement_plan(
    source: Source,
    frames_per_scene: int = 6,
    areas: tuple[float, ...] = HELDOUT_AREAS,
    peaks: tuple[float, ...] = HELDOUT_PEAKS,
    seed: int = 0,
) -> list[dict[str, Any]]:
    """Per held-out frame (the frames heldout_plan picks): the relight and identity
    twins, stretch and bend at every support area and push on the plain and the relit
    B, and each pinned whole-picture move on the plain and the relit B. The relit
    examples share the twin's lighting, as the relit pastes do."""
    plan = []
    for e in heldout_plan(source, frames_per_scene, areas=(), seed=seed):
        plan.append(e)
        if e["recipe"] != "identity":
            continue  # each frame's twins come as relight, identity: add after the pair
        item = e["item"]
        rs = plan[-2]["params"]["relight_seed"]
        for recipe in HELDOUT_LOCAL_FIELDS:
            for area in areas:
                for peak in peaks:
                    for relit in (False, True):
                        params = {"area": area, "peak": peak, "relit": relit, "relight_seed": rs}
                        plan.append(
                            {"item": item, "recipe": recipe, "seed": seed, "params": params}
                        )
        for recipe, pinned in HELDOUT_WHOLE_PICTURE:
            for relit in (False, True):
                params = {**pinned, "relit": relit, "relight_seed": rs}
                plan.append({"item": item, "recipe": recipe, "seed": seed, "params": params})
    return plan


# Weak local shifts on the held-out frames. A head that stops reading the small
# field shifts a lighting change causes (0.2 to 0.5 ref-px) may also stop reading weak real
# shifts; the held-out plans above start at a push of 4 and a move of 2 ref-px, so this
# plan reads below them, from the lower end of the training draw (1 ref-px).
WEAK_REFPX = (1.0, 1.5, 2.0, 3.0)  # push of a local field, distance of a moved object
WEAK_AREAS = (0.02, 0.05)


def heldout_weak_plan(
    source: Source,
    frames_per_scene: int = 6,
    seed: int = 0,
    refpx: tuple[float, ...] = WEAK_REFPX,
    areas: tuple[float, ...] = WEAK_AREAS,
) -> list[dict[str, Any]]:
    """Per held-out frame (the frames heldout_plan picks): the relight and identity twins,
    stretch and bend at every push and area, and a moved object at every distance and
    area, each on the plain and the relit B (the twin's lighting)."""
    plan = []
    for e in heldout_plan(source, frames_per_scene, areas=(), seed=seed):
        plan.append(e)
        if e["recipe"] != "identity":
            continue
        item = e["item"]
        rs = plan[-2]["params"]["relight_seed"]
        for area in areas:
            for push in refpx:
                for relit in (False, True):
                    tail = {"relit": relit, "relight_seed": rs}
                    for recipe in HELDOUT_LOCAL_FIELDS:
                        params = {"area": area, "peak": push, **tail}
                        plan.append(
                            {"item": item, "recipe": recipe, "seed": seed, "params": params}
                        )
                    params = {"area": area, "distance_refpx": push, **tail}
                    plan.append({"item": item, "recipe": "move", "seed": seed, "params": params})
    return plan


# Real camera pairs (the "camera" recipe on the scannetpp and megadepth
# sources). Per source this many training pairs; a val cache takes --n-scale 0.05.
CAMERA_RECIPE = "camera"
CAMERA_COUNTS = {"scannetpp": 2000, "megadepth": 2000}


def camera_plan(source: Source, n: int, seed: int = 0) -> list[dict[str, Any]]:
    """``n`` camera pairs drawn as :func:`train_plan` draws (a scene uniformly, then one
    of its pairs), ordered by scene so that a cache worker loads each scene's mesh or
    scene info once rather than once per pair. The order does not change any example."""
    plan = train_plan(source, {CAMERA_RECIPE: n}, seed=seed)
    return sorted(plan, key=lambda e: source.scene_of(e["item"]))


def every_item_plan(source: Source) -> list[dict[str, Any]]:
    """Every item of the source once as a camera pair, in the source's order (an
    evaluation population such as the ScanNet++ DEV ladder)."""
    return [{"item": it, "recipe": CAMERA_RECIPE, "seed": 0, "params": {}} for it in source.items()]


def dev_composed_plan(
    source: Source,
    n: int,
    frames_per_scene: int = 6,
    seed: int = 0,
    recipes: tuple[str, ...] = COMPOSED_RECIPES,
) -> list[dict[str, Any]]:
    """``n`` composed pairs on the frames heldout_plan picks (the frames of the held-out
    caches of the same source and seed), each followed by its twin (``twin=True``): the
    same frame and the same move without the violation. The recipes come in shuffled
    rounds of all of ``recipes`` and the frames in shuffled rounds of all frames, so each
    recipe is drawn n / len(recipes) times (to one) on frames spread over the scenes. Each
    pair pins its B (``relit`` alternating per recipe, ``relight_seed`` the frame's relight
    twin's lighting) and its move (``wp_seed``, the homography's own generator); the twin
    takes the same parameters plus ``twin``."""
    frames, lighting = [], {}
    for e in heldout_plan(source, frames_per_scene, areas=(), seed=seed):
        if e["recipe"] == "relight":
            frames.append(e["item"])
            lighting[e["item"]] = e["params"]["relight_seed"]
    if not frames or not recipes:
        raise ValueError("no frames or no recipes to draw from")
    rng = np.random.default_rng(zlib.crc32(f"{seed}/dev_composed".encode()))

    def rounds(pool: list) -> list:
        out = []
        while len(out) < n:
            out += [pool[int(i)] for i in rng.permutation(len(pool))]
        return out[:n]

    recipe_seq = rounds(list(recipes))
    frame_seq = rounds(frames)
    seen: dict[str, int] = {}
    plan = []
    for k, (recipe, item) in enumerate(zip(recipe_seq, frame_seq, strict=True)):
        j = seen[recipe] = seen.get(recipe, -1) + 1
        ws = zlib.crc32(f"{seed}/{item}/{recipe}/{k}/wp".encode()) & 0x7FFFFFFF
        params = {"relit": j % 2 == 1, "relight_seed": lighting[item], "wp_seed": ws}
        plan.append({"item": item, "recipe": recipe, "seed": seed, "params": params})
        plan.append(
            {"item": item, "recipe": recipe, "seed": seed, "params": {**params, "twin": True}}
        )
    return plan


def composed_fit_filter(
    plan: list[dict[str, Any]],
    deviations: list[tuple[float, float] | None],
    tol: float,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """A composed plan without the pairs whose target fit left the drawn move.

    ``deviations``: one per plan entry, (A->B, B->A) in ref-px
    (``builder.recipes.composed.fit_deviations``) for a composed pair, None for a twin: a
    twin holds no violation and is judged by its pair. A pair goes if either value is
    above ``tol`` or is no number, and its twin (the same item, recipe, seed and
    parameters plus ``twin``) goes with it. Returns the kept entries in plan order and one
    record per dropped entry (index in ``plan``, item, recipe, seed, params,
    fit_dev_refpx, reason)."""
    if len(deviations) != len(plan):
        raise ValueError(f"one deviation per plan entry: {len(deviations)} for {len(plan)}")

    def pair_key(e: dict[str, Any]) -> str:
        params = {k: v for k, v in e["params"].items() if k != "twin"}
        return json.dumps([e["item"], e["recipe"], e["seed"], params], sort_keys=True)

    pairs: set[str] = set()
    bad: set[str] = set()
    for i, (e, d) in enumerate(zip(plan, deviations, strict=True)):
        if e["recipe"] not in COMPOSED_RECIPES:
            raise ValueError(f"entry {i}: {e['recipe']!r} is not a composed recipe")
        if e["params"].get("twin"):
            continue
        if d is None:
            raise ValueError(
                f"entry {i} ({e['recipe']} on {e['item']}): a pair without a deviation"
            )
        pairs.add(pair_key(e))
        if not all(float(v) <= tol for v in d):  # no number counts as above
            bad.add(pair_key(e))
    kept, dropped = [], []
    for i, (e, d) in enumerate(zip(plan, deviations, strict=True)):
        twin = bool(e["params"].get("twin"))
        key = pair_key(e)
        if twin and key not in pairs:
            raise ValueError(f"entry {i} ({e['recipe']} on {e['item']}): a twin without its pair")
        if key not in bad:
            kept.append(e)
            continue
        dropped.append(
            {
                "index": i,
                "item": e["item"],
                "recipe": e["recipe"],
                "seed": e["seed"],
                "params": e["params"],
                "fit_dev_refpx": None if twin else [float(d[0]), float(d[1])],
                "reason": "twin of a dropped pair" if twin else "fit",
            }
        )
    return kept, dropped


def composed_twin_plan(index: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """The exact twin of every composed pair of a built cache (``index``: its records, in
    order): the same frame under the same move with the same start of B, without the
    violation. The move is pinned by the parameters the pair drew (``wp_params`` of its
    meta, taken as an "own" draw, so no number is drawn again whatever size the pair had)
    and the start of B by its ``relit`` and ``relight_seed``. The readers showed that a head
    trained on composed pairs reads the holes the matcher leaves on a moved picture as
    local; the twin holds the same holes with an empty target."""
    if not index:
        raise ValueError("no composed pair to draw a twin of")
    plan = []
    for i, r in enumerate(index):
        m = r.get("meta", {})
        if r["recipe"] not in COMPOSED_RECIPES or m.get("twin") is not False:
            raise ValueError(f"record {i} ({r['recipe']} on {r['item']}) is not a composed pair")
        params = {
            "twin": True,
            "wp_size": "own",
            "wp_params": dict(m["wp_params"]),
            "relit": m["relit"],
            "relight_seed": m["relight_seed"],
        }
        plan.append({"item": r["item"], "recipe": r["recipe"], "seed": r["seed"], "params": params})
    return plan
