"""Label fixes, and the resume guard over them.

Epsilon rescale. romatch's warp_kpts projects with x / (z + 1e-4)
(clone romatch/utils/utils.py, the "+1e-4 to avoid zero depth" line), so every
label is pulled toward pixel (0, 0) by u * 1e-4 / z px: up to 0.37 px on Hypersim
identity pairs and 0.54 px at BlendedMVS corners (14 of 113 scenes have depth
below 0.5). ``EpsilonRescale`` multiplies a sample's two depth maps and the
translation of T_1to2 by ``DEPTH_POSE_SCALE``, a power of two. Multiplying by a
power of two is exact in floating point, and the warp is linear in (depth,
translation) up to the projection's division, so unprojection, the rigid motion,
the covisibility test and the relative depth gate are bit-identical to the
unscaled sample; only the epsilon shrinks, to u * 1e-4 / (2^16 z): 3e-7 px at
z = 0.3 and u = 64, below 1e-4 px at 560 for z >= 0.01 and 0.0085 px at z = 1e-4
(the smallest positive depth sampled in the real-data check: 0.0126, BlendedMVS).
Rotation, K, images and masks are untouched. One fixed scale rather than one per sample: exact by
construction, no data-dependent branch, and float32 headroom is not a concern
(depth 1e5 becomes 6.6e9). The wrapper draws nothing, so the keyed item streams
are unchanged; train_geowarp.build_cells and build_val_cells wrap every
train and val cell with it (tests/unit/test_epsilon_rescale.py).

Resume guard. v1 checkpoints carry ``label_fixes`` (this module's flags); a key a
checkpoint lacks counts as its LEGACY value (what runs 1-4 and the scouts trained
with), and a resume that would change any of them stops (check_resume). v2 has no
per-flag guard: these four settings are keys of its recipe file, every
checkpoint stores the recipe and its sha256, and a resume under any other recipe
hash stops (geowarp_v2_lib.check_recipe_hash_resume); configs/recipes/b201_scout.json
carries the LEGACY values the B scouts ran.
"""

from __future__ import annotations

import torch

EPSILON_RESCALE_MODES = ("on", "off")
EPSILON_RESCALE_TRAINER_DEFAULT = "on"
DEPTH_POSE_SCALE = 2.0**16
# the loss's depth read (13 a): get_gt_warp's depth_interpolation_mode, which reaches
# the loss only through the GeoWarp clone patch romatch_geowarp_loss_depth_read.patch
LOSS_DEPTH_READ_MODES = ("nearest", "bilinear")
LOSS_DEPTH_READ_TRAINER_DEFAULT = "nearest"
# the multilum scenes excluded for camera drift (13 b): relabel = use the validated ones
# with their measured drift (multilum_drift.py), exclude = leave them all out
MULTILUM_DRIFT_MODES = ("relabel", "exclude")
MULTILUM_DRIFT_TRAINER_DEFAULT = "relabel"

# value a checkpoint written before a flag existed trained with
LEGACY = {
    "mask_resize": "nearest",
    "epsilon_rescale": "off",
    "loss_depth_read": "bilinear",
    "multilum_drift": "exclude",
}


def rescale_item(item: dict, scale: float = DEPTH_POSE_SCALE) -> dict:
    """A shallow copy of a cell's sample with both depths and the translation of
    T_1to2 multiplied by ``scale``; every other entry is the same object."""
    out = dict(item)
    out["im_A_depth"] = item["im_A_depth"] * scale
    out["im_B_depth"] = item["im_B_depth"] * scale
    t = item["T_1to2"].clone()
    t[:3, 3] = t[:3, 3] * scale
    out["T_1to2"] = t
    return out


class EpsilonRescale(torch.utils.data.Dataset):
    """One training or val cell with ``rescale_item`` applied to every sample.
    Attributes the trainer reads from a cell (seed, stream, gate_note, ...) are
    delegated to the wrapped dataset."""

    def __init__(self, dataset, scale: float = DEPTH_POSE_SCALE) -> None:
        self.dataset = dataset
        self.scale = float(scale)

    def __len__(self) -> int:
        return len(self.dataset)

    def __getitem__(self, i: int) -> dict:
        return rescale_item(self.dataset[i], self.scale)

    def __getattr__(self, name: str):
        # only reached when normal lookup fails; never for "dataset" itself, so a
        # half-built instance (unpickling in a DataLoader worker) cannot recurse
        inner = self.__dict__.get("dataset")
        if inner is None or name.startswith("__"):
            raise AttributeError(name)
        return getattr(inner, name)


def wrap_cells(cells: dict, mode: str) -> dict:
    """{name: cell} with every cell wrapped when ``mode`` is "on"."""
    if mode not in EPSILON_RESCALE_MODES:
        raise ValueError(f"unknown --epsilon-rescale {mode!r}; expected {EPSILON_RESCALE_MODES}")
    if mode == "off":
        return dict(cells)
    return {k: EpsilonRescale(v) for k, v in cells.items()}


def label_fix_state(args) -> dict:
    """The checkpoint entry: every LEGACY flag at this run's value."""
    return {"label_fixes": {k: getattr(args, k) for k in LEGACY}}


def check_resume(ck: dict, args) -> None:
    """None when the checkpoint trained with this run's label fixes (missing keys =
    LEGACY); SystemExit naming every difference otherwise."""
    old = {**LEGACY, **ck.get("label_fixes", {})}
    diffs = [f"{k} {old[k]} -> {getattr(args, k)}" for k in LEGACY if old[k] != getattr(args, k)]
    if diffs:
        raise SystemExit(
            "refusing to resume: the checkpoint trained with other label fixes ("
            + "; ".join(diffs)
            + "; a missing key counts as the value before the flag existed). Pass the "
            "checkpoint's values to continue the run as it was."
        )
