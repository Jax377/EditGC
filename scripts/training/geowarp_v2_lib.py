"""Pure helpers for the RoMa v2 GeoWarp trainer, its smoke test and its probe.

RV2 denotes the romav2 2.0.1 wheel. V1 denotes the patched RoMa checkout.

Importable WITHOUT romav2 and without romatch (torch only), so the CPU unit tests
in tests/unit/test_geowarp_v2_adapter.py run in the main venv. Everything that
needs romav2 imports it lazily inside the function.

What lives here:
  * the objective adapter `v2_corresps` (v2 predictions -> the per-scale dict that
    V1's patched RobustLosses consumes) and the scale mapping it encodes;
  * `forward_train`, the lr-only, one-direction RoMa v2 forward without the
    inference decorator and without `assert not self.training`;
  * ImageNet un-normalisation (the cells emit normalised tensors, v2 wants [0, 1]);
  * parameter partition, learning-rate rule and the AdamW builder;
  * joint or per-group grad clipping, full or refiners-only training;
  * recipe files: schema validators, --override parsing, the canonical
    JSON and its sha256, and the resume guard over the stored hash;
  * the EMA of the trainable parameters;
  * the non-finite-step guard that replaces v1's GradScaler skip;
  * checkpoint filtering (no frozen DINOv3 in the file) and the strict
    missing-keys check used by the probe loader AND by resume;
  * the v1 (1, H, 2W, 4) warp layout for the probe, including v1's
    out-of-bounds handling (certainty 0 where the warp leaves [-1, 1], warp clamped);
  * torch numerics flags (legacy API family only) and the one-model-per-process
    guard (RV2/features.py:65 patches the DINOv3 CLASS forward).
"""

# ruff: noqa: N803, N806  (img_A, H, W, B: romav2's own names, kept for line-by-line comparison)
from __future__ import annotations

import hashlib
import json
import math
import os
from collections import OrderedDict
from collections.abc import Callable, Iterable, Mapping
from contextlib import contextmanager
from pathlib import Path

import torch

# The authors' 2.0.1 release: 2.0.0's refiner fed the already
# warped B features into the local correlation; 2.0.1 fixes that input and ships retrained
# refiners in a new file (DINOv3 and matcher bit-identical to 2.0.0's romav2.pt). 2.0.0-era
# checkpoints (the five B pilots, geowarp_b_null_lr0) carry base romav2_2.0.0 and are refused.
ROMAV2_VERSION = "2.0.1"
BASE_TAG = f"romav2_{ROMAV2_VERSION}"
ROMAV2_WEIGHTS_FILE = (
    "romav2.0.1.pt"  # basename of the URL RoMaV2.__init__ loads (RV2/romav2.py:99)
)
# sha256 of romav2.0.1.pt, pinned in tests/unit/test_weight_integrity.py (UPSTREAM_WEIGHTS)
ROMAV2_SHA256 = "1557dec0d21b62366465f7ff4d5fdf228cc695d0582e196ad2b80e05230828b7"
DINOV3_HUB_DIR = "facebookresearch_dinov3_adc254450203739c8149213a7a69d8d905b4fcfa"
# Only the frozen DINOv3 lives under "f." (RV2/romav2.py:101); it comes from the
# hashed base file, so checkpoints do not carry an unchanged ViT-L.
EXCLUDED_PREFIXES = ("f.",)

IMAGENET_MEAN = (0.485, 0.456, 0.406)  # RV2/normalizers.py:5, extra_cells._normalize
IMAGENET_STD = (0.229, 0.224, 0.225)

# ---- scale mapping -------------------------------------------------------------
# v2 has no stride-16 or stride-8 warp. Its stages are the matcher (DPT head,
# down_ratio 4, so stride 4) and the refiners at strides 4, 2, 1. The refiners map
# one-to-one onto loss scales 4, 2, 1. The matcher needs its own key and that key
# must be > local_largest_scale (8): RobustLosses gates scales <= 8 with
# `prev_epe`, which is unbound at the first scale processed (V1
# robust_loss.py:150-153, 172), so any first key <= 8 raises UnboundLocalError.
# 16 is therefore forced, not chosen. RobustLosses takes h, w from the certainty
# tensor, so the matcher term's GT is computed at its own stride-4 grid.
MATCHER_KEY = 16
REFINER_STRIDES = (4, 2, 1)
LOSS_KEYS = (MATCHER_KEY, *REFINER_STRIDES)
# v1 trainer settings, unchanged; both trainers build the loss from these plus
# --loss-depth-read (train_geowarp.build_objective); without it RobustLosses' own
# default (bilinear) applies, as in runs 1-4 and the early runs
LOSS_KWARGS = dict(
    ce_weight=0.01,
    local_dist={1: 4, 2: 4, 4: 8, 8: 8},
    local_largest_scale=8,
    alpha=0.5,
    c=1e-4,
)

PARAM_GROUPS = ("matcher", "refiners", "features")


# ---- images --------------------------------------------------------------------
def _stats(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    mean = torch.tensor(IMAGENET_MEAN, device=x.device, dtype=x.dtype)[None, :, None, None]
    std = torch.tensor(IMAGENET_STD, device=x.device, dtype=x.dtype)[None, :, None, None]
    return mean, std


def imagenet_normalize(x: torch.Tensor) -> torch.Tensor:
    """(B, 3, H, W) in [0, 1] -> ImageNet-normalised (what the cells emit)."""
    mean, std = _stats(x)
    return (x - mean) / std


def unnormalize_imagenet(x: torch.Tensor) -> torch.Tensor:
    """Inverse of the cells' TupleNormalize: x * std + mean. Not clamped: the
    inverse is exact up to float rounding and v2's own match() resize is not
    clamped either. v2 applies imagenet() itself inside the DINOv3 wrapper and
    VGG.forward (RV2/features.py:32, 139), so feeding the cell tensors directly
    would normalise twice."""
    mean, std = _stats(x)
    return x * std + mean


def check_unit_range(x: torch.Tensor, tol: float = 0.05) -> None:
    """Raise if a batch that should be in [0, 1] is not (double-normalisation or a
    missed un-normalise). A normalised image spans about [-2.1, 2.6]."""
    lo, hi = float(x.min()), float(x.max())
    if lo < -tol or hi > 1 + tol:
        raise ValueError(
            f"image batch outside [0, 1] (min {lo:.3f}, max {hi:.3f}): v2 expects "
            "un-normalised input; was unnormalize_imagenet skipped or applied twice?"
        )


# ---- objective adapter ---------------------------------------------------------
def _bchw(t: torch.Tensor) -> torch.Tensor:
    return t.permute(0, 3, 1, 2).float()


def v2_corresps(preds: Mapping) -> OrderedDict:
    """v2 predictions -> the corresps dict V1's patched RobustLosses consumes.

    RobustLosses reads per scale `flow` (B, 2, h, w; absolute normalised target
    coordinates, x then y) and `certainty` (B, 1, h, w; a logit). v2's `warp` is
    the same quantity channels-last (pixel-centre grid identical to V1
    get_gt_warp: RV2/geometry.py:18-32 vs V1 utils.py:332-341), and the overlap
    logit is confidence[..., 0]. Channels 1-3 of the refiner confidence are
    Cholesky precision parameters (RV2/refiner.py:201-211); they are not passed
    to the loss. Insertion order is the processing order: 16, 4, 2, 1.
    """
    m = preds["matcher"]
    out: OrderedDict = OrderedDict()
    out[MATCHER_KEY] = {
        "flow": _bchw(m["warp_AB"]),
        "certainty": _bchw(m["confidence_AB"][..., :1]),
    }
    for ps in REFINER_STRIDES:
        r = preds[f"refiner_{ps}_AB"]
        out[ps] = {"flow": _bchw(r["warp"]), "certainty": _bchw(r["confidence"][..., :1])}
    return out


def gate_thresholds_px(width: int, local_dist: Mapping[int, float] | None = None) -> dict:
    """Pixel radius of RobustLosses' local gate per refiner scale at a given
    width: threshold (2/512) * local_dist[s] * s in normalised units, applied to
    the previous scale's EPE. Informational (run header, tests)."""
    ld = local_dist or LOSS_KWARGS["local_dist"]
    return {s: (2 / 512) * ld[s] * s * width / 2 for s in REFINER_STRIDES}


# ---- forward -------------------------------------------------------------------
def forward_train(model, img_A: torch.Tensor, img_B: torch.Tensor, *, b_feats_no_grad=True):
    """The lr branch of RoMaV2.forward (RV2/romav2.py:162-270) with H_hr=None and
    bidirectional=False, minus `@torch.inference_mode()` and minus `assert not
    self.training`. Inputs in [0, 1], (B, 3, H, W), H and W multiples of 16.

    Differences from the shipped forward, all gradient-neutral:
      * the matcher gets a COPY of each descriptor feature list, because
        _compute_head_preds overwrites f_list_A[-1] in the caller's list
        (RV2/matcher.py:58-59);
      * with b_feats_no_grad the B-side VGG pyramid is computed without a graph.
        Every use of it is gradient-dead in 2.0.1 as in 2.0.0: proj(f_B) is sampled
        under no_grad into f_BA (RV2/refiner.py:160-163), and the unwarped proj(f_B)
        that 2.0.1 passes to the native local correlation is sampled there under
        no_grad too (RV2/local_correlation.py:61-72, unchanged in 2.0.1). BatchNorm running
        stats still update from the B batch in train mode, as in the official
        forward. The smoke test asserts gradient equality with and without it.
    """
    from romav2.romav2 import _interpolate_warp_and_confidence

    if torch.get_float32_matmul_precision() != "highest":
        raise RuntimeError("float32 matmul precision must be 'highest' (RV2/romav2.py:170)")
    _, C, H, W = img_A.shape
    if C != 3 or H % 16 or W % 16 or img_B.shape != img_A.shape:
        raise ValueError(f"need (B, 3, H, W) pairs with H, W multiples of 16, got {img_A.shape}")
    preds: OrderedDict = OrderedDict()
    f_A = model.f(img_A)  # frozen DINOv3, bf16, eval forced inside its wrapper
    f_B = model.f(img_B)
    m = model.matcher(list(f_A), list(f_B), img_A=img_A, img_B=img_B, bidirectional=False)
    preds["matcher"] = m
    warp, conf = m["warp_AB"], m["confidence_AB"]
    scale_factor = torch.tensor(
        (W / model.anchor_width, H / model.anchor_height), device=img_A.device
    )
    rf_A = model.refiner_features(img_A)
    with torch.set_grad_enabled(torch.is_grad_enabled() and not b_feats_no_grad):
        rf_B = model.refiner_features(img_B)
    if list(model.refiners.keys()) != [str(s) for s in REFINER_STRIDES]:
        raise RuntimeError(f"unexpected refiner order {list(model.refiners.keys())}")
    for ps_str, refiner in model.refiners.items():
        ps = int(ps_str)
        warp, conf = _interpolate_warp_and_confidence(
            warp=warp, confidence=conf, H=H, W=W, patch_size=ps, zero_out_precision=False
        )
        out = refiner(
            f_A=rf_A[ps],
            f_B=rf_B[ps],
            prev_warp=warp,
            prev_confidence=conf,
            scale_factor=scale_factor,
        )
        preds[f"refiner_{ps}_AB"] = out
        warp, conf = out["warp"], out["confidence"]
    preds["warp_AB"], preds["confidence_AB"] = warp, conf
    return preds


# ---- parameters and learning rates ---------------------------------------------
def partition_params(named_parameters: Iterable[tuple[str, torch.nn.Parameter]]) -> dict:
    """Split trainable parameters by name prefix, fail loud.

    `f.*` (DINOv3) must be frozen; matcher.* -> "matcher" (mv_vit, its input
    projection, DPT head); refiners.* -> "refiners"; refiner_features.* (VGG19BN)
    -> "features". Any other trainable name raises."""
    groups: dict[str, list[tuple[str, torch.nn.Parameter]]] = {g: [] for g in PARAM_GROUPS}
    for name, p in named_parameters:
        if name.startswith(EXCLUDED_PREFIXES):
            if p.requires_grad:
                raise RuntimeError(f"frozen descriptor parameter is trainable: {name}")
            continue
        if not p.requires_grad:
            continue
        if name.startswith("matcher."):
            groups["matcher"].append((name, p))
        elif name.startswith("refiners."):
            groups["refiners"].append((name, p))
        elif name.startswith("refiner_features."):
            groups["features"].append((name, p))
        else:
            raise RuntimeError(f"trainable parameter outside the known groups: {name}")
    return groups


def group_lrs(
    step_size: int,
    *,
    base_lr: float = 4e-4,
    matcher_batch: int = 128,
    refine_batch: int = 64,
    feat_lr_mult: float = 0.1,
    lr_mult: float = 1.0,
) -> dict[str, float]:
    """Linear LR rule, written in v1's form. v1: STEP_SIZE * 1e-4 / 8 ==
    4e-4 * STEP_SIZE / 32 (upstream v1 batch 32). v2 trained its matcher at batch
    128 and its refiners at 64. Here 4e-4 is the base of the example below.
    At effective batch 8: matcher 2.5e-5, refiners 5e-5, VGG features
    5e-5 * feat_lr_mult (default 0.1 -> 5e-6, v1's absolute VGG LR).
    lr_mult (--lr-mult) scales base_lr, so all three groups move
    together; feat_lr_mult still applies on top."""
    base_lr = base_lr * lr_mult
    refine = base_lr * step_size / refine_batch
    return {
        "matcher": base_lr * step_size / matcher_batch,
        "refiners": refine,
        "features": refine * feat_lr_mult,
    }


def group_grad_norms(groups: Mapping[str, list]) -> dict[str, float]:
    """Pre-clip L2 grad norm per group and in total (NaN/inf propagate)."""
    out = {}
    sq = 0.0
    for g, items in groups.items():
        grads = [p.grad.detach().float().norm() for _, p in items if p.grad is not None]
        n = float(torch.stack(grads).norm()) if grads else 0.0
        out[g] = n
        sq += n * n
    out["total"] = sq**0.5
    return out


# ---- clipping mode and trainable set (recipe keys clip_mode, trainable) ----------
# The pilot geowarp_b_pilot ran one joint clip over all groups: the 117M-param
# matcher held almost all of the pre-clip norm, so after clipping the refiners and
# VGG features moved at 1e-5 to 1e-6 relative per step. "per-group"
# clips each optimizer group to the same clip; "refiners" freezes the matcher
# (the paper's stage-2 analogue).
CLIP_MODES = ("joint", "per-group")
TRAINABLE_MODES = ("full", "refiners")


def clip_grads(groups: Mapping[str, list], max_norm: float, mode: str) -> tuple[dict, bool]:
    """Clip in place, then return (post-clip group_grad_norms, clipped).

    joint: one clip_grad_norm_ over every parameter of every group (v1, the
    pilot). per-group: clip_grad_norm_ separately on each non-empty group, each
    with the same max_norm, so a dominant group cannot starve the others.
    `clipped` is True when any scaling below 1 was applied."""
    if mode not in CLIP_MODES:
        raise ValueError(f"clip mode {mode!r} not in {CLIP_MODES}")
    clip = torch.nn.utils.clip_grad_norm_
    if mode == "joint":
        params = [p for items in groups.values() for _, p in items]
        clipped = bool(params) and float(clip(params, max_norm)) > max_norm
    else:
        clipped = False
        for items in groups.values():
            params = [p for _, p in items]
            if params and float(clip(params, max_norm)) > max_norm:
                clipped = True
    return group_grad_norms(groups), clipped


def apply_trainable(model: torch.nn.Module, mode: str) -> int:
    """'refiners': set requires_grad False on every matcher.* parameter (the
    weights stay in the model and so in every checkpoint, unchanged); partition_params
    then leaves the matcher group empty. 'full': no change. Returns the number of
    parameters frozen here. The matcher has no BatchNorm, no dropout and no
    train-time RoPE augmentation at the base cfg (RV2 matcher.py, vit/), so its
    train/eval mode does not change its output."""
    if mode not in TRAINABLE_MODES:
        raise ValueError(f"trainable {mode!r} not in {TRAINABLE_MODES}")
    if mode == "full":
        return 0
    n = 0
    for name, p in model.named_parameters():
        if name.startswith("matcher."):
            p.requires_grad_(False)
            n += p.numel()
    return n


def optimizer_param_groups(groups: Mapping[str, list], lrs: Mapping[str, float]) -> list[dict]:
    """AdamW param groups in PARAM_GROUPS order, one per NON-EMPTY group (an empty
    group would hold a frozen matcher's slot and confuse resume)."""
    return [
        {"params": [p for _, p in groups[g]], "lr": lrs[g], "name": g}
        for g in PARAM_GROUPS
        if groups[g]
    ]


def make_optimizer(
    groups: Mapping[str, list], lrs: Mapping[str, float], weight_decay: float
) -> torch.optim.AdamW:
    """AdamW over optimizer_param_groups with the recipe's decoupled weight decay
    (0 for the v2 rounds, 0.01 for the earlier runs)."""
    return torch.optim.AdamW(optimizer_param_groups(groups, lrs), weight_decay=weight_decay)


# ---- recipe files -----------------------------------------------------
# A run's training configuration is ONE flat JSON object (configs/recipes/<name>.json).
# A schema maps every key to a validator (key, value) -> normalised value that raises
# SystemExit naming the key. The canonical form (sorted keys, no whitespace) of the
# normalised recipe is what is hashed, printed and stored in every checkpoint, so key
# order, layout and 1 vs 1.0 in the file do not change the hash.
Validator = Callable[[str, object], object]


def _bad(key: str, rule: str, value) -> SystemExit:
    return SystemExit(f"recipe key {key!r}: expected {rule}, got {value!r}")


def _is_number(value) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def r_int(ok: Callable[[int], bool] = lambda v: True, rule: str = "an int") -> Validator:
    """A JSON integer (never a bool, never 2.0) for which ok() holds."""

    def check(key, value):
        if isinstance(value, bool) or not isinstance(value, int) or not ok(value):
            raise _bad(key, rule, value)
        return int(value)

    return check


def r_float(ok: Callable[[float], bool] = lambda v: True, rule: str = "a number") -> Validator:
    """A finite JSON number for which ok() holds, stored as float (so 1 and 1.0 are
    the same recipe); never a bool."""

    def check(key, value):
        if not _is_number(value) or not math.isfinite(value) or not ok(float(value)):
            raise _bad(key, rule, value)
        return float(value)

    return check


def r_bool() -> Validator:
    def check(key, value):
        if not isinstance(value, bool):
            raise _bad(key, "true or false", value)
        return value

    return check


def r_choice(choices: Iterable[str]) -> Validator:
    choices = tuple(choices)

    def check(key, value):
        if not isinstance(value, str) or value not in choices:
            raise _bad(key, f"one of {choices}", value)
        return value

    return check


def r_str_list() -> Validator:
    """A list of non-empty strings without commas (MegaDepth scene ids)."""

    def check(key, value):
        if not isinstance(value, list) or not all(
            isinstance(s, str) and s and "," not in s for s in value
        ):
            raise _bad(key, "a list of non-empty strings without commas", value)
        return list(value)

    return check


def r_ascending_ints(choices: Iterable[int]) -> Validator:
    """A non-empty list of distinct JSON integers from `choices` in ascending order
    (Hypersim tranches): one spelling per set, so the hash names the set."""
    choices = tuple(choices)
    rule = f"a non-empty ascending list of distinct ints from {choices}"

    def check(key, value):
        if (
            not isinstance(value, list)
            or not value
            or any(isinstance(v, bool) or not isinstance(v, int) or v not in choices for v in value)
            or value != sorted(set(value))
        ):
            raise _bad(key, rule, value)
        return [int(v) for v in value]

    return check


def r_shares(cells: Iterable[str]) -> Validator:
    """Every cell named, each share a finite number >= 0, not all 0 (the trainer
    renormalises over the cells whose share is above 0; a 0 cell is never built)."""
    cells = tuple(cells)
    rule = f"an object naming exactly the cells {cells}, each a number >= 0, not all 0"

    def check(key, value):
        if not isinstance(value, dict) or set(value) != set(cells):
            raise _bad(key, rule, value)
        out = {}
        for c in cells:
            v = value[c]
            if not _is_number(v) or not math.isfinite(v) or v < 0:
                raise _bad(key, rule, value)
            out[c] = float(v)
        if not sum(out.values()) > 0:
            raise _bad(key, rule, value)
        return out

    return check


def validate_recipe(raw, schema: Mapping[str, Validator]) -> dict:
    """The normalised recipe, or SystemExit: an unknown key, a missing key (every key
    is explicit, there are no trainer defaults) or a value its validator refuses."""
    if not isinstance(raw, dict):
        raise SystemExit(f"a recipe is one JSON object, got {type(raw).__name__}")
    unknown, missing = sorted(set(raw) - set(schema)), sorted(set(schema) - set(raw))
    problems = []
    if unknown:
        problems.append(f"unknown key(s) {unknown}")
    if missing:
        problems.append(f"missing key(s) {missing}")
    if problems:
        raise SystemExit("recipe: " + "; ".join(problems))
    return {k: schema[k](k, raw[k]) for k in sorted(schema)}


def parse_override(text: str) -> tuple[str, object]:
    """--override key=value: the value as JSON (224, 0.02, true, ["a", "b"]), else as
    the plain string (epoch, nearest-exact)."""
    key, sep, value = text.partition("=")
    key = key.strip()
    if not sep or not key:
        raise SystemExit(f"--override {text!r}: expected key=value")
    try:
        return key, json.loads(value)
    except json.JSONDecodeError:
        return key, value


def apply_overrides(raw: Mapping, overrides: Iterable[str], schema: Mapping) -> dict:
    """A copy of the file's recipe with the --override values in place; an unknown
    key or a key given twice stops."""
    out, seen = dict(raw), set()
    for text in overrides:
        key, value = parse_override(text)
        if key not in schema:
            raise SystemExit(f"--override {text!r}: unknown key {key!r}")
        if key in seen:
            raise SystemExit(f"--override: key {key!r} given twice")
        seen.add(key)
        out[key] = value
    return out


def _unique_keys(pairs: list) -> dict:
    keys = [k for k, _ in pairs]
    dup = sorted({k for k in keys if keys.count(k) > 1})
    if dup:
        raise SystemExit(f"recipe: key(s) {dup} appear twice in one object")
    return dict(pairs)


def load_recipe(path, overrides: Iterable[str], schema: Mapping) -> tuple[dict, str]:
    """(effective recipe, sha256 of the file's own recipe): the file validated as it
    is, then again with the overrides applied. A key that appears twice in the file
    stops (json would keep the last one silently)."""
    path = Path(path)
    try:
        raw = json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=_unique_keys)
    except FileNotFoundError:
        raise SystemExit(f"recipe {path} not found") from None
    except json.JSONDecodeError as exc:
        raise SystemExit(f"recipe {path}: not valid JSON ({exc})") from None
    file_recipe = validate_recipe(raw, schema)
    recipe = validate_recipe(apply_overrides(raw, overrides, schema), schema)
    return recipe, recipe_sha256(file_recipe)


def canonical_json(recipe: Mapping) -> str:
    """Sorted keys, no whitespace, ASCII, no NaN: the bytes the recipe hash covers."""
    return json.dumps(
        recipe, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False
    )


def recipe_sha256(recipe: Mapping) -> str:
    return hashlib.sha256(canonical_json(recipe).encode("ascii")).hexdigest()


_ABSENT = "<absent>"


def check_recipe_hash_resume(ck: Mapping, recipe: Mapping) -> None:
    """--resume continues the checkpoint's recipe unchanged: the same file content and
    the same --override values. SystemExit, with the differing keys, on any other
    recipe; on a checkpoint written before recipe files (its `recipe` is the old
    vars(args) json string and it has no hash); and on a stored recipe that does not
    hash to its stored sha256. Replaces the per-flag guards."""
    stored, stored_sha = ck.get("recipe"), ck.get("recipe_sha256")
    if stored_sha is None or not isinstance(stored, Mapping):
        raise SystemExit(
            "refusing to resume: the checkpoint was written before recipe files "
            "and carries no recipe hash. Relaunch the run under a recipe."
        )
    if recipe_sha256(stored) != stored_sha:
        raise SystemExit(
            "refusing to resume: the checkpoint's stored recipe does not hash to its "
            f"recipe_sha256 {stored_sha[:12]} (file damaged or edited)"
        )
    now = recipe_sha256(recipe)
    if now == stored_sha:
        return None
    diffs = [
        f"{k} {stored.get(k, _ABSENT)} -> {recipe.get(k, _ABSENT)}"
        for k in sorted(set(stored) | set(recipe))
        if stored.get(k, _ABSENT) != recipe.get(k, _ABSENT)
    ]
    raise SystemExit(
        f"refusing to resume: recipe sha256 {now[:12]} is not the checkpoint's "
        f"{stored_sha[:12]} ({'; '.join(diffs)}). A resume repeats the recipe file and every "
        "--override unchanged; a changed recipe is a new run id."
    )


# ---- EMA of the trainable parameters ------------------------------------
class ParamEMA:
    """Exponential moving average of the trainable parameters: an fp32 shadow per
    parameter, initialised at the weights it is built from (the base weights: the
    trainer builds it before any step and before a resume loads its own shadow), and
    after every optimizer step shadow = decay * shadow + (1 - decay) * param.

    `averaged_state_dict` is the model state dict with every shadowed parameter
    replaced by its EMA (cast to the parameter's dtype); buffers (frozen BatchNorm
    statistics) stay as in the model. `swapped` runs a block on the EMA weights and
    restores the trained weights bit for bit."""

    def __init__(self, named_params: Iterable[tuple[str, torch.nn.Parameter]], decay: float):
        if not (_is_number(decay) and 0.0 < decay < 1.0):  # NaN fails the comparison
            raise ValueError(f"EMA decay must lie in (0, 1), got {decay!r}")
        self.decay = float(decay)
        self.updates = 0
        self.params = list(named_params)
        self.shadow: OrderedDict[str, torch.Tensor] = OrderedDict(
            (n, p.detach().float().clone()) for n, p in self.params
        )

    @torch.no_grad()
    def update(self) -> None:
        w = 1.0 - self.decay
        for n, p in self.params:
            self.shadow[n].lerp_(p.detach().float(), w)
        self.updates += 1

    def state_dict(self) -> dict:
        """References to the live shadow (as module.state_dict()): save it before the
        next update."""
        return {"decay": self.decay, "updates": self.updates, "shadow": OrderedDict(self.shadow)}

    def load_state_dict(self, sd: Mapping) -> None:
        if float(sd["decay"]) != self.decay:
            raise ValueError(f"EMA decay {sd['decay']} in the checkpoint, {self.decay} now")
        saved = sd["shadow"]
        if set(saved) != set(self.shadow):
            raise ValueError(
                "EMA parameter set differs from the checkpoint's: "
                f"missing {sorted(set(self.shadow) - set(saved))[:5]}, "
                f"extra {sorted(set(saved) - set(self.shadow))[:5]}"
            )
        with torch.no_grad():
            for n, t in self.shadow.items():
                if saved[n].shape != t.shape:
                    raise ValueError(f"EMA parameter {n}: shape {tuple(saved[n].shape)} saved")
                t.copy_(saved[n])
        self.updates = int(sd["updates"])

    def averaged_state_dict(self, model_state: Mapping) -> OrderedDict:
        missing = [n for n in self.shadow if n not in model_state]
        if missing:
            raise KeyError(f"EMA parameters not in the state dict: {missing[:5]}")
        return OrderedDict(
            (k, self.shadow[k].to(v.dtype) if k in self.shadow else v)
            for k, v in model_state.items()
        )

    @contextmanager
    def swapped(self):
        raw = [p.detach().clone() for _, p in self.params]
        with torch.no_grad():
            for n, p in self.params:
                p.copy_(self.shadow[n])
        try:
            yield
        finally:
            with torch.no_grad():
                for (_, p), r in zip(self.params, raw, strict=True):
                    p.copy_(r)


def snapshot_params(groups: Mapping[str, list]) -> dict[str, list[torch.Tensor]]:
    """Detached copies of every parameter, per group, taken right before
    optimizer.step() (input of group_update_ratios). Same device as the weights."""
    return {g: [p.detach().clone() for _, p in items] for g, items in groups.items()}


def group_update_ratios(groups: Mapping[str, list], before: Mapping[str, list]) -> dict:
    """Relative step per group, |p_after - p_before| / |p_before| (L2 over the
    whole group), as smoke step 5 measured it. Empty group (frozen matcher): NaN.
    Includes AdamW's decoupled weight decay (lr * weight_decay relative per step: at
    the B scouts' 0.01 a floor of 2.5e-7 matcher, 5e-7 refiners, 5e-8 features)."""
    out = {}
    for g, items in groups.items():
        if not items:
            out[g] = float("nan")
            continue
        num = den = 0.0
        for (_, p), b in zip(items, before[g], strict=True):
            num += float((p.detach() - b).float().norm()) ** 2
            den += float(b.float().norm()) ** 2
        out[g] = (num / max(den, 1e-30)) ** 0.5
    return out


def update_ratio_due(opt_step: int, every: int) -> bool:
    """True on every `every`-th optimizer step (1-based); every <= 0 = never."""
    return every > 0 and opt_step % every == 0


def step_with_update_ratio(optimizer, groups: Mapping[str, list], measure: bool):
    """optimizer.step(); with `measure` the trainable weights are copied right
    before it and group_update_ratios is returned, otherwise None and no copy
    (the non-logging steps cost nothing extra)."""
    before = snapshot_params(groups) if measure else None
    optimizer.step()
    return group_update_ratios(groups, before) if measure else None


def update_ratio_cells(ratio: Mapping | None) -> list[str]:
    """grad_log.csv upd_ratio_{matcher,refiners,features} cells: empty strings
    when the step was not measured (non-logging or skipped step); on a measured
    step '%.6g', so an empty group (frozen matcher) reads 'nan'."""
    if ratio is None:
        return [""] * len(PARAM_GROUPS)
    return [f"{ratio[g]:.6g}" for g in PARAM_GROUPS]


class NonFiniteGuard:
    """Replaces the skip that v1's GradScaler did silently (train_geowarp.py
    train_k_steps_accum: GradScaler.step skips inf/NaN steps). Without a scaler a
    single non-finite gradient would reach AdamW and poison every weight.

    check(total_norm) -> True when the step may be taken. A non-finite norm is a
    skipped step; `max_consecutive` skips in a row raise RuntimeError."""

    def __init__(self, max_consecutive: int = 5):
        self.max_consecutive = max_consecutive
        self.consecutive = 0
        self.total_skipped = 0

    def check(self, total_norm: float) -> bool:
        if torch.isfinite(torch.as_tensor(total_norm)):
            self.consecutive = 0
            return True
        self.consecutive += 1
        self.total_skipped += 1
        if self.consecutive >= self.max_consecutive:
            raise RuntimeError(
                f"{self.consecutive} consecutive non-finite gradient steps; aborting"
            )
        return False


# ---- checkpoints ---------------------------------------------------------------
def strip_excluded(state_dict: Mapping, prefixes=EXCLUDED_PREFIXES) -> OrderedDict:
    return OrderedDict((k, v) for k, v in state_dict.items() if not k.startswith(tuple(prefixes)))


def check_load_result(missing, unexpected, model_keys, prefixes=EXCLUDED_PREFIXES) -> None:
    """After load_state_dict(strict=False): nothing unexpected, and the missing
    keys are EXACTLY the excluded-prefix keys of the model (so every trainable
    tensor was restored and only the frozen base was left as built)."""
    if unexpected:
        raise RuntimeError(f"unexpected keys in checkpoint: {sorted(unexpected)[:10]}")
    want = {k for k in model_keys if k.startswith(tuple(prefixes))}
    got = set(missing)
    if got != want:
        extra = sorted(got - want)[:10]
        absent = sorted(want - got)[:10]
        raise RuntimeError(
            f"missing keys != excluded prefixes {tuple(prefixes)}: not restored {extra}; "
            f"excluded keys unexpectedly present {absent}"
        )


def load_v2_weights(model, ck: Mapping) -> None:
    """Load a v2 GeoWarp checkpoint dict into an already-built RoMaV2 (one model
    per process: never build a second one to load into). Used by the probe AND
    by the trainer's resume, so both share the same strict check."""
    if ck.get("base") != BASE_TAG:
        raise RuntimeError(f"checkpoint base {ck.get('base')!r} != {BASE_TAG!r}")
    if ck.get("base_sha256") != ROMAV2_SHA256:
        raise RuntimeError("checkpoint was trained from different base weights (sha256 mismatch)")
    # Pinned, not read from the file: a checkpoint declaring extra prefixes (say
    # "matcher.") would otherwise pass the missing-keys check with those modules
    # silently left at base weights.
    declared = tuple(ck.get("excluded_prefixes", EXCLUDED_PREFIXES))
    if declared != EXCLUDED_PREFIXES:
        raise RuntimeError(f"checkpoint excluded_prefixes {declared} != pinned {EXCLUDED_PREFIXES}")
    res = model.load_state_dict(ck["model"], strict=False)
    check_load_result(
        res.missing_keys, res.unexpected_keys, model.state_dict().keys(), EXCLUDED_PREFIXES
    )


def save_atomic(obj, path: Path) -> None:
    """torch.save to `{name}.tmp`, then os.replace: a crash or a full disk
    mid-write leaves the previous file (or nothing), never a truncated `path`.
    The tmp name does not match the trainer's / watcher's ckpt_step*.pt glob."""
    path = Path(path)
    tmp = path.with_name(path.name + ".tmp")
    try:
        torch.save(obj, tmp)
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


RESUME_ONLY_KEYS = ("optimizer", "lr_scheduler", "ema")


def slim_checkpoint(path: Path) -> bool:
    """Rewrite a checkpoint without the state only a resume reads (optimizer,
    scheduler, EMA shadow), atomically. Both weight sets (`model`, and `model_raw`
    on an EMA run), and so state_dict_sha256(ck["model"]), are unchanged. Returns
    False if there was nothing to drop. OSError propagates (the caller decides)."""
    ck = torch.load(path, map_location="cpu", weights_only=True)
    if not any(k in ck for k in RESUME_ONLY_KEYS):
        return False
    for k in RESUME_ONLY_KEYS:
        ck.pop(k, None)
    save_atomic(ck, path)
    return True


def state_dict_sha256(state_dict: Mapping) -> str:
    """sha256 over the tensors of a state dict (sorted keys; name, dtype, shape and
    raw bytes). Identifies the WEIGHTS, so it is unchanged when a checkpoint is
    rewritten without its optimizer state (--slim-old-ckpts); the probe pins this,
    not the file hash."""
    h = hashlib.sha256()
    for k in sorted(state_dict):
        t = state_dict[k].detach().cpu().contiguous()
        h.update(f"{k}|{t.dtype}|{tuple(t.shape)}\n".encode())
        h.update(t.reshape(-1).view(torch.uint8).numpy().tobytes())
    return h.hexdigest()


def cuda_peak_memory(device) -> dict | None:
    """Peak allocated and reserved CUDA memory of this process so far, GiB (torch's
    caching allocator, so other processes on a shared GPU do not count); None off
    CUDA. The trainer prints it at every checkpoint, so a short GPU run measures its
    own VRAM."""
    device = torch.device(device)
    if device.type != "cuda":
        return None
    return {
        "max_allocated_gib": round(torch.cuda.max_memory_allocated(device) / 2**30, 2),
        "max_reserved_gib": round(torch.cuda.max_memory_reserved(device) / 2**30, 2),
    }


def nonfinite_tensors(named: Iterable[tuple[str, torch.Tensor]]) -> list[str]:
    """Names of floating tensors holding NaN/inf. For model.named_buffers(): a
    non-finite train-mode forward writes NaN into BN running stats before the
    grad-norm guard can skip the step, and train-mode BN never reads them back,
    so only eval (val, probe) would see it."""
    return [n for n, t in named if t.is_floating_point() and not bool(torch.isfinite(t).all())]


def code_fingerprint(paths: Iterable[Path], root: Path) -> dict[str, str]:
    """{path: sha256} for the code and configs that define a run. Keys are
    relative to `root` (posix) when the file lies under it, else the bare file
    name; missing files map to "missing"."""
    out = {}
    root = Path(root).resolve()
    for p in paths:
        p = Path(p).resolve()
        try:
            key = p.relative_to(root).as_posix()
        except ValueError:
            key = p.name
        out[key] = sha256_file(p) if p.is_file() else "missing"
    return dict(sorted(out.items()))


def fingerprint_digest(fp: Mapping[str, str]) -> str:
    """One short digest over a code_fingerprint dict (for log lines)."""
    return hashlib.sha256(json.dumps(dict(fp), sort_keys=True).encode()).hexdigest()[:12]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 24), b""):
            h.update(chunk)
    return h.hexdigest()


def resolved_base_weights() -> Path:
    """Where RoMaV2.__init__'s load_state_dict_from_url finds the base weights."""
    return Path(torch.hub.get_dir()) / "checkpoints" / ROMAV2_WEIGHTS_FILE


def verify_base_weights() -> Path:
    p = resolved_base_weights()
    if not p.is_file():
        raise SystemExit(
            f"{p} missing: RoMaV2() would download it. Link or copy "
            f"external/cache/hub/checkpoints/{ROMAV2_WEIGHTS_FILE} into this TORCH_HOME first."
        )
    digest = sha256_file(p)
    if digest != ROMAV2_SHA256:
        raise SystemExit(f"{p} sha256 {digest} != pinned {ROMAV2_SHA256}")
    hub_repo = Path(torch.hub.get_dir()) / DINOV3_HUB_DIR
    if not (hub_repo / "hubconf.py").is_file():
        raise SystemExit(f"{hub_repo} missing: torch.hub.load would try the network")
    return p


# ---- runtime settings ----------------------------------------------------------
def set_local_corr(mode: str) -> str:
    """'native' forces RV2's pure-torch local correlation by nulling the module
    global the dispatch reads at call time (RV2/local_correlation.py:118). The
    fused kernel imports in WSL ~/roma_env but not in the Windows probe venv, and
    2.0.1's "Fixes to local-corr" are the refiner's correlation input only
    (local_correlation.py is byte-identical to 2.0.0), so native is the default
    everywhere."""
    import romav2.local_correlation as lc

    if mode == "native":
        lc.local_corr = None
    elif mode == "fused":
        if lc.local_corr is None:
            raise SystemExit("--local-corr fused requested but local_corr does not import")
    else:
        raise ValueError(mode)
    return "native" if lc.local_corr is None else "fused"


def pin_torch_flags(*, cudnn_tf32: bool = True) -> dict:
    """Legacy API family only (romav2 itself reads get_float32_matmul_precision;
    mixing with the fp32_precision API is avoided). cudnn TF32 governs the fp32
    convs outside autocast (disp_emb, warp_head, confidence_head, DPT
    output_conv2); True is torch's default and what the Windows v2 baselines ran."""
    torch.set_float32_matmul_precision("highest")
    torch.backends.cudnn.allow_tf32 = bool(cudnn_tf32)
    return torch_flags()


def torch_flags() -> dict:
    return {
        "matmul_precision": torch.get_float32_matmul_precision(),
        "cudnn_allow_tf32": bool(torch.backends.cudnn.allow_tf32),
        "cuda_matmul_allow_tf32": bool(torch.backends.cuda.matmul.allow_tf32),
    }


_BUILT = {"n": 0}


def build_romav2(*, setting: str = "base", compile: bool = False):
    """The ONLY way the trainer, smoke and probe build RoMa v2. RV2/features.py:65
    assigns the wrapped forward to the DINOv3 CLASS with a closure bound to the
    instance built last, so a second RoMaV2() in the same process silently routes
    the first one's descriptor through the second one's DINO."""
    if _BUILT["n"]:
        raise RuntimeError("a RoMaV2 was already built in this process (one model per process)")
    from romav2 import RoMaV2

    model = RoMaV2(RoMaV2.Cfg(setting=setting, compile=compile))
    _BUILT["n"] += 1
    return model


# ---- probe layout --------------------------------------------------------------
def normalized_grid(H: int, W: int, device=None, dtype=torch.float32) -> torch.Tensor:
    """(1, H, W, 2) pixel-centre grid, x then y; same formula as
    RV2 get_normalized_grid and V1 get_gt_warp."""
    ys = torch.linspace(-1 + 1 / H, 1 - 1 / H, H, device=device, dtype=dtype)
    xs = torch.linspace(-1 + 1 / W, 1 - 1 / W, W, device=device, dtype=dtype)
    gy, gx = torch.meshgrid(ys, xs, indexing="ij")
    return torch.stack((gx, gy), dim=-1)[None]


def apply_v1_oob(warp: torch.Tensor, overlap: torch.Tensor):
    """V1 match() (V1 models/matcher.py:930-933): certainty 0 wherever either
    warp coordinate leaves [-1, 1], then clamp the warp. warp (1, H, W, 2),
    overlap (1, H, W). Returns new tensors."""
    wrong = (warp.abs() > 1).any(dim=-1)
    return warp.clamp(-1, 1), overlap.masked_fill(wrong, 0.0)


def v1_layout(warp_AB, overlap_AB, warp_BA, overlap_BA, *, v1_oob: bool = True):
    """v2 match() outputs -> V1's symmetric layout, so roma_v1_probe.pair_stats
    runs unchanged: warp (1, H, 2W, 4) with the A half cat(grid, warp_AB) and the
    B half cat(warp_BA, grid); certainty (1, H, 2W) = cat(overlap_AB, overlap_BA).
    v2's overlap is (1, H, W, 1) and is squeezed here."""

    def sq(o):
        return o[..., 0] if o.dim() == 4 else o

    oa, ob = sq(overlap_AB).float(), sq(overlap_BA).float()
    wa, wb = warp_AB.float(), warp_BA.float()
    if v1_oob:
        wa, oa = apply_v1_oob(wa, oa)
        wb, ob = apply_v1_oob(wb, ob)
    _, H, W, _ = wa.shape
    grid = normalized_grid(H, W, device=wa.device)
    a_half = torch.cat((grid, wa), dim=-1)
    b_half = torch.cat((wb, grid), dim=-1)
    return torch.cat((a_half, b_half), dim=2), torch.cat((oa, ob), dim=2)


# ---- pre-launch guards for round 1 (F1, F2) ----
ROUND1_EFFECTIVE_BATCH = 64  # the scouted LRs are defined at batch 64


def check_built_cells(recipe_shares: Mapping[str, float], built: Mapping[str, float]) -> None:
    """v1's build_cells drops a cell whose data directory is absent and renormalises the
    shares; a round must not start on that. The built set must equal the recipe's cells
    with share > 0, and the error names the difference."""
    want = {k for k, v in recipe_shares.items() if v > 0}
    have = set(built)
    if want != have:
        missing, extra = sorted(want - have), sorted(have - want)
        raise SystemExit(
            f"cells built differ from the recipe's cells with share > 0: missing {missing}, "
            f"unexpected {extra} (a missing data directory would otherwise be dropped and the "
            "shares renormalised silently)"
        )


BATCH_RULE_EXEMPT = (
    "b201_scout.json",
)  # known scout recipes (batch 8); everything else is enforced


def is_batch_rule_exempt(path) -> bool:
    """The batch rule is enforced for every recipe except the known scouts listed above (a renamed
    copy or symlink of a round-1 recipe is therefore still checked)."""
    return Path(str(path)).name in BATCH_RULE_EXEMPT


def check_effective_batch(recipe: Mapping, allow: bool = False, enforce: bool = True) -> None:
    """batch_size * accum_steps must be 64 in a round-1 recipe. `enforce`
    is False for other recipes (scouts, test fixtures). `allow` is the measurement jobs' bypass;
    it is announced loudly and recorded in the run header and every checkpoint."""
    eff = recipe["batch_size"] * recipe["accum_steps"]
    if not enforce or eff == ROUND1_EFFECTIVE_BATCH:
        return
    if allow:
        print(
            f"!!! EFFECTIVE-BATCH RULE BYPASSED (--allow-effective-batch): {eff} instead of "
            f"{ROUND1_EFFECTIVE_BATCH}; not a round-1 run",
            flush=True,
        )
        return
    raise SystemExit(
        f"recipe: batch_size {recipe['batch_size']} x accum_steps {recipe['accum_steps']} = {eff}, "
        f"round 1 needs {ROUND1_EFFECTIVE_BATCH}; write the micro-batch "
        "identically into both round-1 recipes"
    )
