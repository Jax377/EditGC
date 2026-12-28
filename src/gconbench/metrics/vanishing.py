"""Vanishing-point consistency metric (Zhou et al. 2019, NeurVPS).

Predicts vanishing points on ``input`` and ``output`` with NeurVPS and reports
their angular drift (degrees, sign-invariant nearest-neighbour). Lower = more
consistent global perspective structure.

Per-dataset checkpoints: NeurVPS ships scene-specific models (SU3 = urban /
man-made, ScanNet = indoor, TMM17 = natural/horizon). The adapter picks one by
``pair.source_id`` via ``_SOURCE_VARIANT`` (a name in no entry is refused), or you
can pin a ``variant`` explicitly. Checkpoints + configs live under
``external/cache/neurvps/Pretrained/...`` (download with the HF client).

Runtime note: NeurVPS's conic-convolution CUDA op is JIT-loaded by torch, which
re-checks the build and needs ``cl`` (MSVC) on PATH even to *load* it. So run
NeurVPS from an "x64 Native Tools Command Prompt for VS 2022" (or any shell with
MSVC active). In a plain shell the op load fails and the call raises: the eval
runners write an ``error:`` row and retry the cell.
CUDA-only: on another device the metric skips (no silent fallback).

License: MIT (zhou13/neurvps).
"""

from __future__ import annotations

import math
import sys
from typing import ClassVar

import numpy as np

from gconbench.metrics._image import load_rgb_uint8
from gconbench.metrics.base import MetricResult, skip_if_unsupported_device
from gconbench.metrics.registry import register
from gconbench.schema import CanonicalPair
from gconbench.utils.device import resolve_device
from gconbench.utils.paths import external_root

# variant -> (config rel path, checkpoint rel path) under external/cache/neurvps
_VARIANTS: dict[str, tuple[str, str]] = {
    "su3": (
        "Pretrained/SU3/Conic_4X/config.yaml",
        "Pretrained/SU3/Conic_4X/checkpoint_best.pth.tar",
    ),
    "scannet": ("Pretrained/ScanNet/config.yaml", "Pretrained/ScanNet/better-result.pth.tar"),
    "tmm17": ("Pretrained/TMM17/config.yaml", "Pretrained/TMM17/checkpoint_latest.pth.tar"),
}

# Reject unknown sources. Indoor and outdoor checkpoints must be consistent
# across edits and camera warps of the same scenes.
_SOURCE_VARIANT: dict[str, str] = {
    "hypersim": "scannet",  # indoor synthetic
    "hypersim_warp": "scannet",  # Hypersim camera ladders (indoor)
    "hypersim_recomb": "scannet",  # Hypersim content-only pairs (indoor)
    "holicity_warp": "su3",  # HoliCity camera ladder (outdoor)
    "multilum": "scannet",  # indoor rooms
    "aligned_images": "su3",  # fixed webcams; the default so far, unchanged
    "user_seed_inputs": "su3",  # calibration seed inputs; the default so far, unchanged
    "metric_audit": "su3",  # synthetic invariant battery (Audit A); the default of its runs of 07-11 and 11-16
    "scannet": "scannet",
    "scannetpp": "scannet",
    "replica": "scannet",
    "holicity": "su3",  # outdoor urban / man-made
    "acdc": "su3",  # outdoor driving
    "structured3d": "scannet",
    "pix3d": "su3",
}
_DEFAULT_VARIANT = "su3"

# variant -> (model, cfg_path, num_vpts, multires)
_MODEL_CACHE: dict[str, tuple] = {}


def _orth(v: np.ndarray) -> np.ndarray:
    x, y, z = v
    o = np.array([0.0, -z, y] if abs(x) < abs(y) else [-z, 0.0, x])
    return o / np.linalg.norm(o)


def _sample_sphere(v: np.ndarray, alpha: float, num_pts: int) -> np.ndarray:
    """Fibonacci-spiral samples within ``alpha`` of direction ``v`` (from NeurVPS eval.py)."""
    v1 = _orth(v)
    v2 = np.cross(v, v1)
    v, v1, v2 = v[:, None], v1[:, None], v2[:, None]
    indices = np.linspace(1, num_pts, num_pts)
    phi = np.arccos(1 + (math.cos(alpha) - 1) * indices / num_pts)
    theta = np.pi * (1 + 5**0.5) * indices
    r = np.sin(phi)
    return (v * np.cos(phi) + r * (v1 * np.cos(theta) + v2 * np.sin(theta))).T


def _resolve_paths(variant: str):
    cfg_rel, ckpt_rel = _VARIANTS[variant]
    root = external_root() / "cache" / "neurvps"
    return root / cfg_rel, root / ckpt_rel


def _apply_config(cfg_path: str) -> None:
    """(Re)apply a variant's config to NeurVPS's global C/M before inference."""
    from neurvps.config import C, M

    C.update(C.from_yaml(filename=cfg_path))
    C.model.im2col_step = 32
    M.update(C.model)


def _load_variant(variant: str, device: str):
    if variant in _MODEL_CACHE:
        return _MODEL_CACHE[variant]
    import torch

    # The clone path is only needed during the load (imports + JIT op warmup);
    # leaving it on sys.path would let the clone's generic top-level names
    # (config/, dataset/, eval.py, ...) shadow later imports in this process
    # (the PiDiNet 'models' shadowing class of bug). The neurvps package stays
    # importable afterwards via sys.modules.
    clone = str(external_root() / "clones" / "neurvps")
    added = clone not in sys.path
    if added:
        sys.path.insert(0, clone)
    try:
        import neurvps
        import neurvps.models
        from neurvps.config import C, M

        cfg, ckpt = _resolve_paths(variant)
        if not ckpt.exists():
            raise FileNotFoundError(f"NeurVPS checkpoint missing for {variant!r}: {ckpt}")
        _apply_config(str(cfg))
        hg = neurvps.models.hg(
            planes=64, depth=M.depth, num_stacks=M.num_stacks, num_blocks=M.num_blocks
        )
        model = neurvps.models.VanishingNet(hg, C.model.output_stride, C.model.upsample_scale)
        state = torch.load(str(ckpt), map_location="cpu")["model_state_dict"]
        state = {k.replace("module.", ""): v for k, v in state.items()}
        # strict: all three variant checkpoints (su3/scannet/tmm17) load with
        # zero missing/unexpected keys; a mismatch means drift and silent wrong
        # scores.
        model.load_state_dict(state, strict=True)
        model = model.to(device).eval()
        # Warm up NeurVPS's lazily-JIT-built conic-conv CUDA op once here, so it
        # is not compiled mid-inference (the lazy build can race on Windows JIT
        # loads). Kept inside the path scope in case the op load imports from
        # the clone.
        with torch.no_grad():
            warm = torch.zeros(1, 3, 512, 512, device=device)
            model(
                {
                    "image": warm,
                    "test": True,
                    "vpts": _sample_sphere(np.array([0.0, 0.0, 1.0]), np.pi / 2, 8),
                }
            )
        info = (model, str(cfg), int(C.io.num_vpts), [float(x) for x in M.multires])
        _MODEL_CACHE[variant] = info
    finally:
        if added and clone in sys.path:
            sys.path.remove(clone)
    return info


def _predict_vps(model, image, num_vpts: int, multires: list[float]) -> np.ndarray:
    """Coarse-to-fine VP estimation (mirrors NeurVPS eval.py). Returns (k, 3) unit dirs."""
    import torch

    n = num_vpts
    vpts = _sample_sphere(np.array([0.0, 0.0, 1.0]), np.pi / 2, 64)
    with torch.no_grad():
        score = model({"image": image, "test": True, "vpts": vpts})[:, -1].cpu().numpy()
    order = np.argsort(-score)
    candidate = [order[0]]
    for i in order[1:]:
        if len(candidate) == n:
            break
        dst = np.min(np.arccos(np.abs(vpts[candidate] @ vpts[i]).clip(max=1.0)))
        if dst < np.pi / n:
            continue
        candidate.append(i)
    vpts_pd = vpts[candidate]
    k = len(vpts_pd)
    for res in range(1, len(multires)):
        cand = [_sample_sphere(vpts_pd[vp], multires[-res], 64) for vp in range(k)]
        with torch.no_grad():
            score = (
                model({"image": image, "test": True, "vpts": np.vstack(cand)})[:, -res - 1]
                .cpu()
                .numpy()
                .reshape(k, -1)
            )
        for i, s in enumerate(score):
            vpts_pd[i] = cand[i][np.argmax(s)]
    return np.asarray(vpts_pd)


def vp_overlay(vps: np.ndarray, focal: float, size: int = 512) -> dict:
    """Project VP directions to image rays for an overlay.

    Uses NeurVPS's own pixel convention (``neurvps/models/vanishing_net.py``
    ``to_pixel``): ``x = w0/w2 * focal * half + half``, ``y = -w1/w2 * focal *
    half + half`` on a ``size x size`` image. For a finite VP we draw rays from
    its (possibly off-image) pixel through anchor points around the frame, so
    they converge at the VP, the classic vanishing-point picture. A
    near-infinite VP (``|w2|`` tiny) is drawn as a family of parallel lines in
    its image direction. Returns ``{"lines", "width", "height"}``.
    """
    half = size / 2.0
    eps = 1e-3
    anchors = [
        (0.0, 0.0),
        (size, 0.0),
        (size, size),
        (0.0, size),
        (half, 0.0),
        (size, half),
        (half, size),
        (0.0, half),
    ]
    lines: list[list[float]] = []
    for w in np.asarray(vps, dtype=np.float64):
        w0, w1, w2 = float(w[0]), float(w[1]), float(w[2])
        if abs(w2) > eps:
            px = w0 / w2 * focal * half + half
            py = -w1 / w2 * focal * half + half
            for ax, ay in anchors:
                lines.append([px, py, ax, ay])
        else:
            norm = math.hypot(w0, w1) + eps
            dx, dy = w0 / norm, -w1 / norm
            pxp, pyp = -dy, dx  # perpendicular
            for o in np.linspace(-half, half, 5):
                cx, cy = half + o * pxp, half + o * pyp
                lines.append([cx - size * dx, cy - size * dy, cx + size * dx, cy + size * dy])
    # NaN/inf coordinates would make the overlay JSON unparseable client-side.
    lines = [ln for ln in lines if all(math.isfinite(c) for c in ln)]
    return {"lines": lines, "width": int(size), "height": int(size)}


def _vp_drift_deg(a: np.ndarray, b: np.ndarray) -> float:
    """Symmetric mean nearest-neighbour angular distance (deg), sign-invariant."""
    a = a / (np.linalg.norm(a, axis=1, keepdims=True) + 1e-9)
    b = b / (np.linalg.norm(b, axis=1, keepdims=True) + 1e-9)
    cos = np.abs(a @ b.T).clip(max=1.0)
    ang = np.degrees(np.arccos(cos))
    return float(0.5 * (ang.min(axis=1).mean() + ang.min(axis=0).mean()))


@register("neurvps_vp_consistency")
class NeurVPSVanishingPointConsistency:
    """Vanishing-point angular drift between a pair's input and output (NeurVPS)."""

    name: ClassVar[str] = "neurvps_vp_consistency"
    requires: ClassVar[frozenset[str]] = frozenset()
    supported_devices: ClassVar[frozenset[str] | None] = frozenset({"cuda"})
    backbone_repo: ClassVar[str] = "https://github.com/zhou13/neurvps"
    backbone_license: ClassVar[str] = "MIT (NeurVPS code), separate ScanNet and SU3 weights"
    source_variant: ClassVar[dict[str, str]] = _SOURCE_VARIANT
    default_variant: ClassVar[str] = _DEFAULT_VARIANT

    def __init__(self, device: str | None = None, variant: str | None = None) -> None:
        self._device = resolve_device(device)
        self._variant_override = variant

    def _resolve_variant(self, pair: CanonicalPair) -> str:
        if self._variant_override is not None:
            return self._variant_override
        try:
            return self.source_variant[pair.source_id]
        except KeyError:
            raise ValueError(
                f"{self.name}: no NeurVPS weights are set for source_id {pair.source_id!r}; add "
                "it to _SOURCE_VARIANT by its scene type or pin a variant"
            ) from None

    def _prep(self, ref):
        import torch
        from PIL import Image

        arr = load_rgb_uint8(ref)
        im = Image.fromarray(arr).resize((512, 512), Image.BILINEAR)
        a = np.asarray(im, dtype=np.float32)  # (512, 512, 3) in [0, 255]
        return torch.from_numpy(a).permute(2, 0, 1)[None].to(self._device)

    def __call__(self, pair: CanonicalPair) -> MetricResult:
        skip = skip_if_unsupported_device(self.name, self._device, self.supported_devices)
        if skip is not None:
            return skip

        variant = self._resolve_variant(pair)
        model, cfg, num_vpts, multires = _load_variant(variant, self._device)
        _apply_config(cfg)  # ensure global C/M match this variant
        vps_in = _predict_vps(model, self._prep(pair.input), num_vpts, multires)
        vps_out = _predict_vps(model, self._prep(pair.output), num_vpts, multires)
        drift = _vp_drift_deg(vps_in, vps_out)
        return MetricResult(
            name=self.name,
            value=drift,
            diagnostic={
                "variant": variant,
                "num_vpts": num_vpts,
                "device": self._device,
                "lower_better": True,
            },
        )

    def render_diagnostics(self, pair: CanonicalPair):
        """Expose predicted vanishing points as converging-ray overlays.

        Reuses the same coarse-to-fine ``_predict_vps`` the score is built from,
        then projects via NeurVPS's ``to_pixel`` convention (:func:`vp_overlay`).
        VPs are computed on the 512x512 grid NeurVPS uses, so the overlay
        coordinates are in that space and the frontend scales them to the image.
        """
        from gconbench.metrics.diagnostics import OVERLAY, DiagnosticBundle, DiagnosticLayer

        variant = self._resolve_variant(pair)
        # _load_variant adds the neurvps clone to sys.path; import config after.
        model, cfg, num_vpts, multires = _load_variant(variant, self._device)
        _apply_config(cfg)
        from neurvps.config import C

        focal = float(C.io.focal_length)
        vps_in = _predict_vps(model, self._prep(pair.input), num_vpts, multires)
        vps_out = _predict_vps(model, self._prep(pair.output), num_vpts, multires)
        return DiagnosticBundle(
            layers=[
                DiagnosticLayer(
                    name="vanishing_points",
                    kind=OVERLAY,
                    input=vp_overlay(vps_in, focal),
                    output=vp_overlay(vps_out, focal),
                    label="Vanishing pts",
                )
            ]
        )
