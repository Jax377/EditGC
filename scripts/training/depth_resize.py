"""Selectable depth resize for the training labels.

Every replay and Hypersim loader resizes its native depth maps to the training
grid before romatch's ``get_gt_warp`` turns depth + pose into labels. Runs 1 to 4
used romatch's ``get_depth_tuple_transform_ops`` (torchvision ``Resize(BILINEAR)``,
antialias on by default since torchvision 0.17). On a downscale that op averages
depths across object edges and pulls zero holes into valid pixels, which the label
gates read as false "no counterpart" or as a displaced warp.

``nearest-exact`` (``F.interpolate(mode="nearest-exact")``) returns, at every
output pixel, the native depth of exactly one source pixel and keeps holes at 0.
romatch ships the same op (``get_depth_tuple_transform_ops_nearest_exact`` /
``TupleResizeNearestExact``, never called upstream), but it hands the tensor to
``F.interpolate`` as is: a 3-D ``(1, H, W)`` tensor is read as 1-D ``(N, C, L)``
and either raises (tuple size) or silently resizes the wrong axis (int size).
The builder here wraps every rank to 4-D and restores it, for both modes.

``bilinear`` is romatch's own op object, called unchanged on 4-D input, so it
reproduces the runs 1 to 4 resize op bit for bit (tests/unit/test_depth_resize_op.py).
It does not reproduce runs 1 to 4's labels: the loaders changed in other ways since
(Hypersim semantic -1 depth kept and per-scene cameras, BlendedMVS inf -> 0, the
training exclusions). The loaders keep
``bilinear`` as their constructor default so audit and instrument scripts that
build them (scripts/gt_audit/resize_ops_audit.py, scripts/geowarp_sens_*) keep
their measured behaviour; the trainers pass ``--depth-resize`` explicitly and
default it to ``nearest-exact``. A resume that would switch the op stops
(``check_resume``) unless the trainer gets ``--allow-depth-resize-change``.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence

import torch
import torch.nn.functional as F  # noqa: N812
from romatch.utils import get_depth_tuple_transform_ops

DEPTH_RESIZE_MODES = ("bilinear", "nearest-exact")
TRAINER_DEFAULT = "nearest-exact"
LOADER_DEFAULT = "bilinear"  # what runs 1-4 trained with; audit scripts rely on it
RUNS_1_TO_4 = "bilinear"  # assumed for checkpoints written before the flag existed

# nomatch_B paste mask resize (audit c2-nomatch-mask-nearest). Legacy "nearest"
# samples floor(j * s), half an output pixel up-left of the pixel-centre grid the
# image, the depth and the loss use, so one boundary row and column of every
# pasted block takes the wrong label; "nearest-exact" samples the footprint centre.
MASK_RESIZE_MODES = ("nearest", "nearest-exact")
MASK_RESIZE_DEFAULT = "nearest"  # loader default: runs 1-4 and the early runs
MASK_RESIZE_TRAINER_DEFAULT = "nearest-exact"


def check_mode(mode: str) -> str:
    if mode not in DEPTH_RESIZE_MODES:
        raise ValueError(f"unknown depth resize {mode!r}; expected one of {DEPTH_RESIZE_MODES}")
    return mode


def check_mask_mode(mode: str) -> str:
    if mode not in MASK_RESIZE_MODES:
        raise ValueError(f"unknown mask resize {mode!r}; expected one of {MASK_RESIZE_MODES}")
    return mode


def resize_nomatch_mask(mask, ht: int, wt: int, mode: str = MASK_RESIZE_DEFAULT) -> torch.Tensor:
    """(H, W) float32 numpy mask -> (ht, wt) float32 tensor with F.interpolate(mode).
    "nearest" is bit-identical to the loaders' op before the flag existed."""
    check_mask_mode(mode)
    t = torch.from_numpy(mask)[None, None]
    return F.interpolate(t, size=(ht, wt), mode=mode)[0, 0]


def _as_4d(t: torch.Tensor, fn: Callable[[torch.Tensor], torch.Tensor]) -> torch.Tensor:
    """Apply a (N, C, H, W) resize to a tensor of rank 2, 3 or 4; same rank out."""
    if t.ndim == 4:
        return fn(t)  # untouched call: the loaders' own rank
    if t.ndim not in (2, 3):
        raise ValueError(f"depth must be (H, W), (C, H, W) or (N, C, H, W); got {tuple(t.shape)}")
    lead = t.shape[:-2]
    out = fn(t.reshape(1, -1, *t.shape[-2:]))
    return out.reshape(*lead, *out.shape[-2:])


class TupleDepthResize:
    """Resize a tuple of depth maps with one op; returns a list (romatch's contract).
    Picklable (no closures), so DataLoader workers under spawn/forkserver can start."""

    def __init__(self, size: Sequence[int], mode: str) -> None:
        self.size = (int(size[0]), int(size[1]))
        self.mode = check_mode(mode)
        self._op = get_depth_tuple_transform_ops(resize=self.size) if mode == "bilinear" else None

    def _resize4d(self, t: torch.Tensor) -> torch.Tensor:
        if self._op is not None:
            return self._op((t,))[0]
        return F.interpolate(t, size=self.size, mode="nearest-exact")

    def __call__(self, im_tuple):
        return [_as_4d(t, self._resize4d) for t in im_tuple]

    def __repr__(self) -> str:
        return f"TupleDepthResize(size={self.size}, mode={self.mode!r})"


def depth_tuple_ops(resize: Sequence[int], mode: str) -> TupleDepthResize:
    """The loaders' depth op: ``ops((d_a, d_b)) -> [d_a', d_b']`` at ``resize`` = (ht, wt)."""
    return TupleDepthResize(resize, mode)


def override_megadepth_depth_ops(dataset, mode: str) -> int:
    """Point every ``MegadepthScene`` inside ``dataset`` (a ConcatDataset, a list of
    scenes, or None) at ``mode``; returns how many scenes were overridden.

    romatch's ``MegadepthScene.__init__`` builds ``self.depth_transform_ops`` with
    ``get_depth_tuple_transform_ops`` and ``__getitem__`` applies it to both depths
    (``depth_A[None, None]``, ``depth_B[None, None]``) before ``rand_shake`` (an
    affine with NEAREST, after the resize) and the flip; nothing else resizes depth
    there. ``bilinear`` leaves the shipped op object in place (runs 1 to 4).
    """
    check_mode(mode)
    if dataset is None:
        return 0
    scenes = getattr(dataset, "datasets", dataset)
    n = 0
    for scene in scenes:
        if not hasattr(scene, "depth_transform_ops"):
            raise AttributeError(
                f"{type(scene).__name__} has no depth_transform_ops; romatch's MegadepthScene "
                "changed and the depth resize override would silently do nothing"
            )
        if mode == "bilinear":
            continue
        scene.depth_transform_ops = depth_tuple_ops((scene.ht, scene.wt), mode)
        n += 1
    return n


def resume_mismatch(ckpt: dict, mode: str) -> str | None:
    """Warning text when a checkpoint was trained with another depth resize, else None.
    Checkpoints without the key predate the flag and used bilinear."""
    old = ckpt.get("depth_resize", RUNS_1_TO_4)
    if old == mode:
        return None
    src = "" if "depth_resize" in ckpt else " (no depth_resize key: written before the flag)"
    return (
        f"WARNING depth resize changed on resume: checkpoint {old}{src}, this run {mode}; "
        "the labels after this step come from a different op"
    )


def check_resume(ckpt: dict, mode: str, allow_change: bool) -> str | None:
    """Resume guard: None when the checkpoint used ``mode``. On a mismatch, stop
    (SystemExit) unless ``allow_change``; then return the warning line to log.
    A run that silently mixes two label ops is not either run."""
    msg = resume_mismatch(ckpt, mode)
    if msg is None or allow_change:
        return msg
    old = ckpt.get("depth_resize", RUNS_1_TO_4)
    raise SystemExit(
        f"refusing to resume: checkpoint trained with --depth-resize {old}, this call passes "
        f"{mode}. Pass --depth-resize {old} to continue the run as it was, or "
        "--allow-depth-resize-change to switch the label op mid-run on purpose."
    )
