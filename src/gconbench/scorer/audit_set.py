"""Blind HoliCity audit with sampled edits and known-answer items.

The label page and ``gconbench.scorer.evaluation`` use the same set.

* 400 test edits, 20 per editor x prompt, seeded
* 48 known-answer items on test crops, about 10 %, a third with a planted wrong suggestion:
  - 16 content-only controls (relight, recolor, retexture on a crop): answer unchanged
  - 16 constructed local violations (added, removed, duplicated, moved, reshaped), half on
    content-only bases, half on preserving-prompt edits that are not among the 400
  - 16 whole-picture moves on content-only bases: shift 0.5 / 1 / 2 / 4 px and zoom
    0.25 / 0.5 / 1 / 2 %, two each; px are px of the 512 crop, which equal ref-px

What keeps a known-answer item from standing out, because a recognisable one measures
nothing. A content-only B, moved or not, is written in one Lanczos pass from the 512 crop
to a 1024 canvas (:func:`present`), the frame of a Gemini output. So a move adds no second
resampling, whose softening would answer the item instead of the move (the sharpness cue
of the human study; shift steps are whole pixels of that canvas, the phases of an unmoved
item), and it has no padding: the border reflects, where a whole-picture recipe's black
sliver would give the move and its direction away. Local violations are the most visible
of several draws, as a blank wall removed is no change at all. Planted boxes look like
real suggestions: same grid, same keys, sorted among the others by area, never more than
the suggester's own maximum, on textured ground and at a new place each time.

Wrong types are outside gconbench.scorer.evaluation.EQUIVALENT_TYPES: a moved object
suggested as "removed" is one of its right readings, not a wrong suggestion.

The whole-picture suggestions stay what the suggester says. Its threshold (10.32 ref-px)
lies above every move here, so each is suggested "unchanged", which is also what a real
small move in an edit gets; the hit rate per size is measured against that.
"""

from __future__ import annotations

import copy
import json
import math
import random
import zlib
from collections.abc import Callable
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image

from gconbench.scorer.builder.core import Base, RecipeResult, Truth
from gconbench.scorer.builder.displace import to_px
from gconbench.scorer.builder.objects import bbox
from gconbench.scorer.builder.sources.holicity import global_relight
from gconbench.scorer.builder.split import holicity_panorama
from gconbench.scorer.constructed import TestEdits, crop_of, recipe_fn, recolor, retexture
from gconbench.scorer.evaluation import iou
from gconbench.scorer.grid import GRID, REFPX, cell_centers
from gconbench.scorer.homography import apply_homography
from gconbench.utils import paths
from gconbench.viewer.label_server import BOX_TYPES, LABELSET_PREFIX
from gconbench.viewer.label_suggest import MAX_BOXES

EDITS_PER_CELL = 20
PRESERVING_PRESETS = ("pre_noop_reemit", "pre_material_plastic")
CONTENT_OPS = ("relight", "recolor", "retexture")
N_CONTROLS = 16
LOCAL = ("added",) * 4 + ("removed", "moved", "reshaped", "duplicated") * 3
WHOLE = tuple(("shift", s) for s in (0.5, 1.0, 2.0, 4.0) for _ in range(2)) + tuple(
    ("zoom", z) for z in (0.25, 0.5, 1.0, 2.0) for _ in range(2)
)
N_LOCAL_ON_EDITS = 8
# Planted wrong suggestions, per group; 16 of 48, the DEV proportion (8 of 24).
N_CONTROL_PHANTOM = 3
N_CONTROL_WHOLE_MOVED = 2
N_LOCAL_MISSING = 3
N_LOCAL_WRONG_TYPE = 3
N_WHOLE_PHANTOM = 5
WRONG_TYPE = {
    "added": "removed",
    "removed": "added",
    "moved": "reshaped",
    "duplicated": "removed",
    "reshaped": "added",
}

PRESENT_SIDE = 1024
AREA_RANGE = (0.02, 0.05)  # the DEV audit's constructed items
RESHAPE_AREA = 0.10  # a stretch's support: its core is a quarter of this
RESHAPE_PEAK_REFPX = 24.0
RESHAPE_BOX_REFPX = 2.0  # the answer box of a reshape: where it moved content this far
MOVE_DISTANCE_REFPX = (130.0, 220.0)  # the two places do not overlap at AREA_RANGE
N_TRIES = 8
KNOWN_GAIN_RANGE = (0.7, 1.35)  # gentler than the training draw: an editor's tone change
KNOWN_RECOLOR_DEG = (15.0, 50.0)
KNOWN_RECOLOR_SAT = (0.8, 1.25)
PHANTOM_AREA = (0.01, 0.06)
PHANTOM_ASPECT = (0.6, 1.6)
PHANTOM_MARGIN = 0.05
PHANTOM_TRIES = 12
PUBLIC_ITEM_KEYS = {"item", "suggestion"}
PUBLIC_SUGGESTION_KEYS = {"whole", "boxes"}
PUBLIC_BOX_KEYS = {"x0", "y0", "x1", "y1", "type"}

SuggestFn = Callable[[Image.Image, Image.Image], dict[str, Any]]


def _crc(s: str) -> int:
    return zlib.crc32(s.encode("utf-8"))


def _rng(seed: int, *parts: str) -> np.random.Generator:
    return np.random.default_rng([seed, *(_crc(p) for p in parts)])


def _plain(obj: Any) -> Any:
    """``obj`` as json-serialisable data."""
    return json.loads(json.dumps(obj, default=float))


# ------------------------------------------------------------------------------- edits


def sample_edits(rows: list[dict[str, Any]], rng: random.Random) -> list[dict[str, Any]]:
    """``EDITS_PER_CELL`` rows per editor x prompt, in a fixed order of cells and rows."""
    cells: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for r in sorted(rows, key=lambda x: x["pair_id"]):
        p = r["provenance"]
        cells.setdefault((p["provider_id"], p["preset_name"]), []).append(r)
    out: list[dict[str, Any]] = []
    for key in sorted(cells):
        if len(cells[key]) < EDITS_PER_CELL:
            raise ValueError(f"cell {key} has only {len(cells[key])} edits")
        out.extend(rng.sample(cells[key], EDITS_PER_CELL))
    return out


def edit_item(row: dict[str, Any]) -> dict[str, Any]:
    if row["input"].get("crop"):
        # The page must show what the metrics read; nothing in this run is aligned.
        raise ValueError(f"{row['pair_id']}: an aligned input has no place in this set")
    return {
        "a": row["input"]["path"],
        "b": row["output"]["path"],
        "_b_img": None,
        "hidden": {"kind": "edit", "pair_id": row["pair_id"]},
    }


# ------------------------------------------------------------------------ known answers


def present(
    img: np.ndarray, side: int = PRESENT_SIDE, h_norm: np.ndarray | None = None
) -> np.ndarray:
    """``img`` on a side x side canvas in one Lanczos pass, its content moved by the
    normalized homography ``h_norm`` (module docstring)."""
    y = cell_centers(side)
    src = y if h_norm is None else apply_homography(np.linalg.inv(h_norm), y)
    p = to_px(src, img.shape[1], img.shape[0]) - 0.5  # cv2 puts pixel centres on integers
    return cv2.remap(
        img,
        p[..., 0].astype(np.float32),
        p[..., 1].astype(np.float32),
        cv2.INTER_LANCZOS4,
        borderMode=cv2.BORDER_REFLECT_101,
    )


def _single_frame(source: TestEdits, crop: str, image_b: np.ndarray) -> Base:
    scene = holicity_panorama(crop)
    return Base(
        dataset=source.dataset,
        scene=scene,
        item=crop,
        image_a=source.crop_image(crop),
        image_b=image_b,
        truth=Truth.identity(),
        donor=source.donor_for(scene),
    )


def content_only(
    source: TestEdits, crop: str, op: str, rng: np.random.Generator
) -> tuple[np.ndarray, dict[str, Any]]:
    """The crop under one content-only change, on its own 512 frame, with its parameters."""
    a = source.crop_image(crop)
    if op == "relight":
        return global_relight(a, rng, KNOWN_GAIN_RANGE), {"gain_range": list(KNOWN_GAIN_RANGE)}
    base = _single_frame(source, crop, a)
    if op == "recolor":
        m = float(rng.uniform(*KNOWN_RECOLOR_DEG))
        angle = m if rng.random() < 0.5 else -m
        res = recolor(base, rng, angle, float(rng.uniform(*KNOWN_RECOLOR_SAT)))
    elif op == "retexture":
        res = retexture(base, rng)
    else:
        raise ValueError(f"unknown content-only change {op!r}")
    return res.image_b, res.meta


def _norm_box(x0: float, y0: float, x1: float, y1: float, w: int, h: int, kind: str) -> dict:
    return {
        "x0": round(x0 / w, 4),
        "y0": round(y0 / h, 4),
        "x1": round(x1 / w, 4),
        "y1": round(y1 / h, 4),
        "type": kind,
    }


def _mask_box(mask: np.ndarray, kind: str) -> dict:
    h, w = mask.shape
    return _norm_box(*bbox(mask), w, h, kind)


def answer_boxes(kind: str, res: RecipeResult) -> list[dict]:
    """The boxes a correct label draws, on the frame of B."""
    if kind in ("added", "removed"):
        return [_mask_box(res.arrays["mask_b"], kind)]
    if kind == "duplicated":
        return [_mask_box(res.arrays["dest_b"], kind)]
    if kind == "moved":
        return [_mask_box(res.arrays["mask_b"], kind), _mask_box(res.arrays["dest_b"], kind)]
    if kind == "reshaped":
        c = cell_centers(GRID)
        d = np.linalg.norm(np.nan_to_num(res.truth.match_ba - c), axis=-1) * REFPX
        m = d >= RESHAPE_BOX_REFPX
        if not m.any():
            raise ValueError("the reshape moved nothing as far as its answer box requires")
        return [_mask_box(m, kind)]
    raise ValueError(f"unknown constructed kind {kind!r}")


def _local_draw(kind: str, variant: int, base: Base, rng: np.random.Generator) -> RecipeResult:
    area = float(rng.uniform(*AREA_RANGE))
    if kind == "added":
        return recipe_fn("add_seamless")(base, rng, area=area, relit=False)
    if kind == "removed":
        return recipe_fn("remove")(base, rng, area=area, relit=False)
    if kind == "duplicated":
        return recipe_fn("duplicate")(base, rng, area=area, relit=False)
    if kind == "moved":
        d = float(rng.uniform(*MOVE_DISTANCE_REFPX))
        return recipe_fn("move")(base, rng, area=area, distance_refpx=d, relit=False)
    if kind == "reshaped":
        recipe = "stretch" if variant % 2 == 0 else "bend"
        return recipe_fn(recipe)(base, rng, area=RESHAPE_AREA, peak=RESHAPE_PEAK_REFPX, relit=False)
    raise ValueError(f"unknown constructed kind {kind!r}")


def _visibility(before: np.ndarray, after: np.ndarray) -> float:
    changed = (before != after).any(axis=-1)
    if not changed.any():
        return 0.0
    return float(np.abs(after.astype(np.float32) - before.astype(np.float32))[changed].mean())


def construct_local(
    kind: str, variant: int, base: Base, seed: int
) -> tuple[RecipeResult, list[dict], float]:
    """The most visible of ``N_TRIES`` draws; a moved object's two places never overlap."""
    best: tuple[float, RecipeResult] | None = None
    for t in range(N_TRIES):
        res = _local_draw(kind, variant, base, _rng(seed, kind, base.item, str(t)))
        if kind == "moved" and (res.arrays["mask_b"] & res.arrays["dest_b"]).any():
            continue
        v = _visibility(base.image_b, res.image_b)
        if best is None or v > best[0]:
            best = (v, res)
    if best is None:
        raise ValueError(f"{kind} on {base.item}: no draw qualified")
    return best[1], answer_boxes(kind, best[1]), best[0]


def _move_params(kind: str, size: float, rng: np.random.Generator, sign: int) -> tuple[str, dict]:
    if kind == "shift":
        # a whole-pixel step of the 1024 canvas along an axis, so the phases do not change
        return "wp_shift", {"shift": size, "direction_deg": float(rng.choice([0, 90, 180, 270]))}
    if kind == "zoom":
        return "wp_zoom", {"scale": 1.0 + sign * size / 100.0}
    raise ValueError(f"unknown whole-picture move {kind!r}")


def _item(
    source: TestEdits, crop: str, b_img: np.ndarray, hidden: dict[str, Any]
) -> dict[str, Any]:
    return {"a": source.crops[crop], "b": None, "_b_img": b_img, "hidden": _plain(hidden)}


def compose_known(
    source: TestEdits,
    sampled: set[str],
    seed: int = 0,
    side: int = PRESENT_SIDE,
) -> list[dict[str, Any]]:
    """The 48 known-answer items, without suggestions; ``sampled`` are the edits in the set."""
    rng = random.Random(f"{seed}/known")
    crops = rng.sample(sorted(source.crops), N_CONTROLS + len(LOCAL) + len(WHOLE))
    controls = crops[:N_CONTROLS]
    local = crops[N_CONTROLS : N_CONTROLS + len(LOCAL)]
    whole = crops[N_CONTROLS + len(LOCAL) :]
    ops = [CONTENT_OPS[i % len(CONTENT_OPS)] for i in range(len(crops))]
    rng.shuffle(ops)
    op_of = dict(zip(crops, ops, strict=True))

    # Bases of the local items that are edits: preserving prompts, square as the set's
    # crops, none of the sampled edits (a near-twin of an item would mark this one).
    pool = [
        r
        for r in source.rows.values()
        if r["pair_id"] not in sampled
        and r["provenance"]["preset_name"] in PRESERVING_PRESETS
        and r["output"]["width"] == r["output"]["height"]
    ]
    editors = sorted({r["provenance"]["provider_id"] for r in pool})
    items: list[dict[str, Any]] = []

    plants = ["phantom"] * N_CONTROL_PHANTOM + ["whole_moved"] * N_CONTROL_WHOLE_MOVED
    plants += [None] * (N_CONTROLS - len(plants))
    rng.shuffle(plants)
    for crop, planted in zip(controls, plants, strict=True):
        img, meta = content_only(source, crop, op_of[crop], _rng(seed, "control", crop))
        hidden = {
            "kind": "control",
            "pair_id": f"control/{crop}",
            "crop": crop,
            "content": op_of[crop],
            "content_meta": meta,
            "answer": {"whole": "unchanged", "boxes": []},
            "planted": planted,
        }
        items.append(_item(source, crop, present(img, side), hidden))

    kinds = list(LOCAL)
    rng.shuffle(kinds)
    on_edit = set(rng.sample(range(len(kinds)), N_LOCAL_ON_EDITS))
    plants = ["missing"] * N_LOCAL_MISSING + ["wrong_type"] * N_LOCAL_WRONG_TYPE
    plants += [None] * (len(kinds) - len(plants))
    rng.shuffle(plants)
    for i, (crop, kind, planted) in enumerate(zip(local, kinds, plants, strict=True)):
        if i in on_edit:
            ed = editors[len(items) % len(editors)]
            cands = [
                r for r in pool if r["provenance"]["provider_id"] == ed and crop_of(r) == crop
            ] or [r for r in pool if crop_of(r) == crop]
            row = rng.choice(sorted(cands, key=lambda r: r["pair_id"]))
            base = source.load(row["pair_id"])
            whole_answer, extra = "unknown", {"base_pair_id": row["pair_id"]}
        else:
            img, meta = content_only(source, crop, op_of[crop], _rng(seed, "local", crop))
            base = _single_frame(source, crop, present(img, side))
            whole_answer, extra = "unchanged", {"content": op_of[crop], "content_meta": meta}
        res, boxes, visible = construct_local(kind, i, base, seed)
        hidden = {
            "kind": "constructed",
            "construct": kind,
            "pair_id": f"constructed/{kind}/{crop}",
            "crop": crop,
            "recipe_meta": res.meta,
            "visibility": visible,
            "answer": {"whole": whole_answer, "boxes": boxes},
            "planted": planted,
            **extra,
        }
        items.append(_item(source, crop, res.image_b, hidden))

    # One plant per item of a size at most, so every size keeps an unplanted item.
    planted_sizes = set(rng.sample(sorted(set(WHOLE)), N_WHOLE_PHANTOM))
    seen: set[tuple[str, float]] = set()
    for crop, (kind, size) in zip(whole, WHOLE, strict=True):
        first = (kind, size) not in seen
        seen.add((kind, size))
        planted = "phantom" if first and (kind, size) in planted_sizes else None
        gen = _rng(seed, "whole", crop)
        img, meta = content_only(source, crop, op_of[crop], gen)
        recipe, params = _move_params(kind, size, gen, 1 if first else -1)
        res = recipe_fn(recipe)(_single_frame(source, crop, img), gen, relit=False, **params)
        h = np.array(res.meta["homography_norm"], dtype=np.float64).reshape(3, 3)
        unit = "px" if kind == "shift" else "%"
        move = {"kind": kind, "size": size, "unit": unit, "refpx": res.meta["move_refpx"]}
        hidden = {
            "kind": "constructed",
            "construct": f"whole_{kind}",
            "pair_id": f"whole/{kind}/{size:g}/{crop}",
            "crop": crop,
            "content": op_of[crop],
            "content_meta": meta,
            "recipe_meta": res.meta,
            "answer": {"whole": "moved", "boxes": [], "move": move},
            "planted": planted,
        }
        items.append(_item(source, crop, present(img, side, h), hidden))
    return items


# ------------------------------------------------------------------------------- plants


def _phantom_box(b_img: np.ndarray, others: list[dict], rng: np.random.Generator) -> dict:
    """A box where nothing changed, on the grid suggestions come on, over texture."""
    h, w = b_img.shape[:2]
    grey = cv2.cvtColor(b_img, cv2.COLOR_RGB2GRAY).astype(np.float32)
    grad = np.hypot(cv2.Sobel(grey, cv2.CV_32F, 1, 0), cv2.Sobel(grey, cv2.CV_32F, 0, 1))
    best: tuple[float, dict] | None = None
    for _ in range(PHANTOM_TRIES):
        area = float(rng.uniform(*PHANTOM_AREA))
        aspect = float(rng.uniform(*PHANTOM_ASPECT))
        bw, bh = math.sqrt(area * aspect), math.sqrt(area / aspect)
        x0 = float(rng.uniform(PHANTOM_MARGIN, 1.0 - PHANTOM_MARGIN - bw))
        y0 = float(rng.uniform(PHANTOM_MARGIN, 1.0 - PHANTOM_MARGIN - bh))
        box = {
            "x0": round(round(x0 * GRID) / GRID, 4),
            "y0": round(round(y0 * GRID) / GRID, 4),
            "x1": round(round((x0 + bw) * GRID) / GRID, 4),
            "y1": round(round((y0 + bh) * GRID) / GRID, 4),
            "type": str(rng.choice(["added", "removed", "moved"])),
        }
        if any(iou(box, o) > 0.0 for o in others):
            continue
        sl = (
            slice(round(box["y0"] * h), round(box["y1"] * h)),
            slice(round(box["x0"] * w), round(box["x1"] * w)),
        )
        score = float(grad[sl].mean())
        if best is None or score > best[0]:
            best = (score, box)
    if best is None:
        raise ValueError("no room for a phantom box beside the real suggestions")
    return best[1]


def _box_area(b: dict) -> float:
    return (b["x1"] - b["x0"]) * (b["y1"] - b["y0"])


def plant(
    suggestion: dict, hidden: dict[str, Any], b_img: np.ndarray, rng: np.random.Generator
) -> dict:
    """The suggestion the page shows for an item with a planted error."""
    kind = hidden["planted"]
    out = copy.deepcopy(suggestion)
    if kind == "phantom":
        phantom = _phantom_box(b_img, out["boxes"], rng)
        keep = sorted(out["boxes"], key=_box_area, reverse=True)[: MAX_BOXES - 1]
        out["boxes"] = sorted([*keep, phantom], key=_box_area, reverse=True)
    elif kind == "whole_moved":
        out["whole"] = "moved"
    elif kind == "missing":
        out["boxes"] = []
    elif kind == "wrong_type":
        right = hidden["answer"]["boxes"][0]
        snapped = {k: round(round(right[k] * GRID) / GRID, 4) for k in ("x0", "y0", "x1", "y1")}
        out["boxes"] = [{**snapped, "type": WRONG_TYPE[right["type"]]}]
    else:
        raise ValueError(f"unknown planted error {kind!r}")
    return out


# ----------------------------------------------------------------------------- assembly


def assemble(
    items: list[dict[str, Any]],
    suggest_fn: SuggestFn,
    out_dir: Path,
    seed: int = 0,
    data_root: Path | None = None,
    log: Callable[[str], None] | None = None,
) -> list[dict[str, Any]]:
    """Shuffle, number, write the constructed images, add suggestions and plants."""
    root = Path(data_root) if data_root is not None else paths.data_root()
    (out_dir / "img").mkdir(parents=True, exist_ok=True)
    order = list(items)
    random.Random(f"{seed}/shuffle").shuffle(order)
    out = []
    for n, it in enumerate(order, start=1):
        item_id = f"i{n:04d}"
        a = Image.open(root / it["a"]).convert("RGB")
        hidden = it["hidden"]
        if it["_b_img"] is not None:
            name = f"img/{item_id}_b.png"
            Image.fromarray(it["_b_img"]).save(out_dir / name)
            b_ref = LABELSET_PREFIX + name
            b = Image.fromarray(it["_b_img"])
        else:
            b_ref = it["b"]
            b = Image.open(root / b_ref).convert("RGB")
        sug = suggest_fn(a, b)
        if hidden.get("planted"):
            hidden["true_suggestion"] = copy.deepcopy(sug)
            sug = plant(sug, hidden, np.asarray(b), _rng(seed, "plant", hidden["pair_id"]))
        out.append({"item": item_id, "a": it["a"], "b": b_ref, "suggestion": sug, "hidden": hidden})
        if log is not None:
            log(f"{item_id} done ({n}/{len(order)})")
    return out


def check_public(public: dict[str, Any]) -> None:
    """Raise if the page's queue carries anything but opaque ids and suggestions."""
    for it in public["items"]:
        if set(it) != PUBLIC_ITEM_KEYS:
            raise ValueError(f"public item carries {sorted(set(it) - PUBLIC_ITEM_KEYS)}")
        sug = it["suggestion"]
        if set(sug) != PUBLIC_SUGGESTION_KEYS:
            raise ValueError(f"public suggestion carries {sorted(sug)}")
        for b in sug["boxes"]:
            if set(b) != PUBLIC_BOX_KEYS or b["type"] not in BOX_TYPES:
                raise ValueError(f"public box carries {sorted(b)}")
        if len(sug["boxes"]) > MAX_BOXES:
            raise ValueError(
                f"{it['item']}: {len(sug['boxes'])} boxes, more than a suggester gives"
            )
    text = json.dumps(public)
    for leak in (
        "hidden",
        "pair_id",
        "planted",
        "answer",
        "control",
        "constructed",
        "kind",
        "generated",
        "labelset",
        ".png",
        ".jpg",
        "holicity",
        "gemini",
        "gpt",
        "klein",
        "pix2pix",
        "pre_",
        "chg_",
    ):
        if leak in text:
            raise ValueError(f"the public queue leaks {leak!r}")
