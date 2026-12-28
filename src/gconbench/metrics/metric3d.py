"""Metric3D v2 (Yin et al. 2024): depth AND surface-normal consistency.

Metric3D v2 predicts metric depth and surface normals from a single image. Two
geometry-consistency metrics are exposed so they can be compared against the
Depth Anything depth metric and against each other:

    - metric3d_depth_consistency  : affine-invariant depth nRMSE (shared helper).
    - metric3d_normal_consistency : mean per-pixel normal angular error (deg).

Both share one cached backbone per (variant, device). The hub model creates
CUDA buffers internally, so the backbone is **CUDA-only**: on a non-CUDA device
the metric skips (no silent CPU fallback).

Install note: loaded via ``torch.hub`` from ``yvanyin/metric3d``. The repo's
``hubconf``/``mono`` package imports ``mmengine`` and ``mmcv.utils``; only the
pure-Python ``mmcv-lite`` is needed (no compiled ``mmcv.ops``). See SETUP_LOG.md.

License: Metric3D code is BSD-2-Clause (verify); ViT backbone derives from
DINOv2. Not tagged substitute (permissive), but verify before redistribution.
"""

from __future__ import annotations

import logging
from typing import ClassVar

from gconbench.metrics._image import load_rgb_uint8
from gconbench.metrics.base import MetricResult, skip_if_unsupported_device
from gconbench.metrics.depth import depth_error_vs_gt
from gconbench.metrics.registry import register
from gconbench.schema import CanonicalPair
from gconbench.utils.device import resolve_device

_log = logging.getLogger(__name__)
_EPS = 1e-8
_HUB_REPO = "yvanyin/metric3d"
_IMAGENET_MEAN = (123.675, 116.28, 103.53)
_IMAGENET_STD = (58.395, 57.12, 57.375)

# Cache loaded backbones across the two metrics so we don't reload per metric.
_BACKBONE_CACHE: dict[tuple[str, str], object] = {}


def _load_backbone(variant: str, device: str):
    key = (variant, device)
    if key not in _BACKBONE_CACHE:
        import torch

        model = torch.hub.load(_HUB_REPO, variant, pretrain=True, trust_repo=True)
        _BACKBONE_CACHE[key] = model.to(device).eval()
    return _BACKBONE_CACHE[key]


class _Metric3DBase:
    """Shared loader + per-image (depth, normal) prediction."""

    requires: ClassVar[frozenset[str]] = frozenset()
    supported_devices: ClassVar[frozenset[str] | None] = frozenset({"cuda"})
    backbone_repo: ClassVar[str] = "https://github.com/YvanYin/Metric3D"
    backbone_license: ClassVar[str] = "BSD-2-Clause (verify); DINOv2-derived weights"
    variant_default: ClassVar[str] = "metric3d_vit_large"
    # Upstream canonical input box for the ViT variants (hubconf demo L157):
    # every image is keep-ratio resized to fit inside it and mean-padded to
    # exactly this size, which also bounds ViT attention memory.
    input_size: ClassVar[tuple[int, int]] = (616, 1064)
    name: ClassVar[str] = ""

    def __init__(self, device: str | None = None, variant: str | None = None) -> None:
        self._device = resolve_device(device)
        self._variant = variant or self.variant_default

    def _predict(self, ref):
        """Return ``(depth (H,W) at the image's original size, normal (3,h',w')
        on the un-padded canonical grid)``, following the upstream canonical
        protocol (hubconf ``__main__`` demo / mono/utils/do_test.py): keep-ratio
        resize into ``input_size`` (cv2.INTER_LINEAR, may upscale), center-pad
        to exactly ``input_size`` with the ImageNet mean, normalize, inference,
        un-pad, bilinear-upsample depth to the original size. Depth stays in
        CANONICAL camera space (no fx/1000 de-canonical scale: consistency and
        vs-GT constructs affine-align, so a global per-image scale is absorbed).
        The old native-res path (skip resize+pad) diverged from the protocol by
        up to -32% on depth nRMSE and let the backbone silently re-stretch
        non-multiple-of-14 inputs (Audit C, docs/metric_fidelity.md).
        """
        import cv2
        import torch

        model = _load_backbone(self._variant, self._device)
        rgb_origin = load_rgb_uint8(ref)
        h0, w0 = rgb_origin.shape[:2]
        scale = min(self.input_size[0] / h0, self.input_size[1] / w0)
        rgb = cv2.resize(
            rgb_origin, (int(w0 * scale), int(h0 * scale)), interpolation=cv2.INTER_LINEAR
        )
        h, w = rgb.shape[:2]
        pad_h, pad_w = self.input_size[0] - h, self.input_size[1] - w
        pad_h_half, pad_w_half = pad_h // 2, pad_w // 2
        pad_info = [pad_h_half, pad_h - pad_h_half, pad_w_half, pad_w - pad_w_half]
        rgb = cv2.copyMakeBorder(
            rgb,
            pad_info[0],
            pad_info[1],
            pad_info[2],
            pad_info[3],
            cv2.BORDER_CONSTANT,
            value=list(_IMAGENET_MEAN),
        )
        mean = torch.tensor(_IMAGENET_MEAN).view(3, 1, 1)
        std = torch.tensor(_IMAGENET_STD).view(3, 1, 1)
        t = ((torch.from_numpy(rgb.transpose((2, 0, 1)).copy()).float() - mean) / std)[None]
        t = t.to(self._device)
        with torch.no_grad():
            out = model.inference({"input": t})
        depth = out[0].squeeze()
        depth = depth[
            pad_info[0] : depth.shape[0] - pad_info[1],
            pad_info[2] : depth.shape[1] - pad_info[3],
        ]
        import torch.nn.functional as F  # noqa: N812

        depth = F.interpolate(depth[None, None], (h0, w0), mode="bilinear").squeeze()
        normal = out[2]["prediction_normal"][:, :3].squeeze(0)  # (3, H, W) padded grid
        normal = normal[
            :,
            pad_info[0] : normal.shape[1] - pad_info[1],
            pad_info[2] : normal.shape[2] - pad_info[3],
        ]
        return depth, normal


def normal_angular_error_map(pred, gt):
    """Per-pixel sign-invariant angular error (deg) + valid mask. NaN invalid.

    ``pred`` is ``(3,H,W)`` or ``(H,W,3)``; ``gt`` is ``(H,W,3)`` on the same
    grid, invalid pixels as NaN or the zero vector. Uses ``arccos|n_pred . n_gt|``
    so it is robust to a global inward/outward sign flip (but NOT a frame/axis
    permutation, fixed upstream). Shared by the scalar metric and the per-region
    breakdown.
    """
    import numpy as np

    pred = np.asarray(pred, dtype=np.float64)
    if pred.ndim == 3 and pred.shape[0] == 3:
        pred = np.transpose(pred, (1, 2, 0))
    gt = np.asarray(gt, dtype=np.float64)
    if pred.shape != gt.shape:
        raise ValueError(f"pred {pred.shape} and gt {gt.shape} must match; resize pred first")

    gnorm = np.linalg.norm(gt, axis=-1)
    pnorm = np.linalg.norm(pred, axis=-1)
    valid = np.isfinite(gt).all(-1) & np.isfinite(pred).all(-1) & (gnorm > 0.5) & (pnorm > _EPS)
    # Divide by max(norm, eps), not norm+eps: for unit vectors the divisor is
    # exactly 1, so identical normals give exactly arccos(1)=0 (arccos is steep
    # near 1, and norm+eps would otherwise report a spurious ~0.01 deg).
    pn = pred / np.maximum(pnorm, _EPS)[..., None]
    gn = gt / np.maximum(gnorm, _EPS)[..., None]
    cos = np.clip(np.abs((pn * gn).sum(-1)), 0.0, 1.0)
    ang = np.where(valid, np.degrees(np.arccos(cos)), np.nan)
    return ang, valid


def normal_angular_error_vs_gt(pred, gt) -> dict[str, float]:
    """Sign-invariant angular-error summary (deg) of predicted vs GT normals."""
    import numpy as np

    ang, valid = normal_angular_error_map(pred, gt)
    n = int(valid.sum())
    if n < 1:
        return {
            "mean_deg": float("nan"),
            "median_deg": float("nan"),
            "pct_within_11_25": float("nan"),
            "pct_within_22_5": float("nan"),
            "n_valid": 0.0,
        }
    v = ang[valid]
    return {
        "mean_deg": float(v.mean()),
        "median_deg": float(np.median(v)),
        "pct_within_11_25": float((v < 11.25).mean()),
        "pct_within_22_5": float((v < 22.5).mean()),
        "n_valid": float(n),
    }


# Metric3D supplies surface normals and ground-truth diagnostics.
# Depth Anything V2 supplies the default depth consistency metric.


@register("metric3d_normal_consistency")
class Metric3DNormalConsistency(_Metric3DBase):
    """Surface-normal consistency: mean per-pixel angular error (degrees)."""

    name = "metric3d_normal_consistency"

    def __call__(self, pair: CanonicalPair) -> MetricResult:
        skip = skip_if_unsupported_device(self.name, self._device, self.supported_devices)
        if skip is not None:
            return skip

        import torch
        import torch.nn.functional as F  # noqa: N812

        _, n_in = self._predict(pair.input)
        _, n_out = self._predict(pair.output)
        if n_out.shape != n_in.shape:
            n_out = F.interpolate(
                n_out[None], size=n_in.shape[-2:], mode="bilinear", align_corners=False
            ).squeeze(0)
        n_in = F.normalize(n_in, dim=0, eps=_EPS)
        n_out = F.normalize(n_out, dim=0, eps=_EPS)
        cos = (n_in * n_out).sum(dim=0).clamp(-1.0, 1.0)
        ang_deg = float(torch.rad2deg(torch.arccos(cos)).mean().item())
        return MetricResult(
            name=self.name,
            value=ang_deg,
            diagnostic={
                "normal_angular_error_deg": ang_deg,
                "variant": self._variant,
                "device": self._device,
                "lower_better": True,
            },
        )

    def render_diagnostics(self, pair: CanonicalPair):
        """Expose predicted surface normals as an RGB layer (n*0.5+0.5).

        Reuses the same ``_predict`` forward the score is built from. The normal
        map colours surface orientation directly, an edit that re-poses a
        surface visibly changes its hue while a texture-only edit does not.
        """
        from gconbench.metrics.diagnostics import RGB, DiagnosticBundle, DiagnosticLayer
        from gconbench.viz.colormap import normals_to_rgb

        _, n_in = self._predict(pair.input)
        _, n_out = self._predict(pair.output)
        return DiagnosticBundle(
            layers=[
                DiagnosticLayer(
                    name="normals",
                    kind=RGB,
                    input=normals_to_rgb(n_in.detach().cpu().numpy()),
                    output=normals_to_rgb(n_out.detach().cpu().numpy()),
                    label="Normals",
                )
            ]
        )


@register("metric3d_depth_vs_gt")
class Metric3DDepthVsGT(_Metric3DBase):
    """Metric3D v2 depth error against ground-truth depth (CUDA-only).

    Predicts depth on ``pair.input`` and compares to ``pair.geometry.depth_gt``,
    scale+shift aligned in depth space (Metric3D outputs depth, not disparity).
    The AbsRel over a GT set is this backbone's depth noise floor. ``requires``
    makes the runner skip pairs without GT.
    """

    name = "metric3d_depth_vs_gt"
    requires: ClassVar[frozenset[str]] = frozenset({"depth_gt"})

    def __call__(self, pair: CanonicalPair) -> MetricResult:
        skip = skip_if_unsupported_device(self.name, self._device, self.supported_devices)
        if skip is not None:
            return skip

        import numpy as np
        import torch.nn.functional as F  # noqa: N812

        from gconbench.metrics._regions import region_breakdown
        from gconbench.metrics.depth import depth_abs_error_map
        from gconbench.utils.paths import resolve_in_data

        gt = np.squeeze(np.load(resolve_in_data(pair.geometry.depth_gt.path))).astype(np.float32)
        depth_pred, _ = self._predict(pair.input)
        pred_r = (
            F.interpolate(
                depth_pred[None, None].float(), size=gt.shape, mode="bilinear", align_corners=False
            )
            .squeeze()
            .cpu()
            .numpy()
        )
        stats = depth_error_vs_gt(pred_r, gt, align_space="depth")
        err_map, valid = depth_abs_error_map(pred_r, gt, "depth")
        per_region = region_breakdown(err_map, valid, pair) if err_map is not None else None
        return MetricResult(
            name=self.name,
            value=stats["absrel"],
            per_region=per_region,
            diagnostic={
                **stats,
                "variant": self._variant,
                "device": self._device,
                "gt_field": "depth_gt",
                "lower_better": True,
            },
        )


@register("metric3d_normal_vs_gt")
class Metric3DNormalVsGT(_Metric3DBase):
    """Metric3D v2 surface-normal error against ground-truth normals (CUDA-only).

    Predicts normals on ``pair.input`` and compares to
    ``pair.geometry.normals_gt`` with a sign-invariant angular error. Reports
    median degrees as the normal noise floor. ``requires`` skips pairs without
    GT normals (e.g. all HoliCity crops until their frame is confirmed).
    """

    name = "metric3d_normal_vs_gt"
    requires: ClassVar[frozenset[str]] = frozenset({"normals_gt"})

    def __call__(self, pair: CanonicalPair) -> MetricResult:
        skip = skip_if_unsupported_device(self.name, self._device, self.supported_devices)
        if skip is not None:
            return skip

        import numpy as np
        import torch.nn.functional as F  # noqa: N812

        from gconbench.metrics._regions import region_breakdown
        from gconbench.utils.paths import resolve_in_data

        gt = np.load(resolve_in_data(pair.geometry.normals_gt.path)).astype(np.float32)  # (H,W,3)
        _, n_pred = self._predict(pair.input)  # (3,h,w)
        n_pred = (
            F.interpolate(
                n_pred[None].float(), size=gt.shape[:2], mode="bilinear", align_corners=False
            )
            .squeeze(0)
            .cpu()
            .numpy()
        )  # (3,H,W)
        ang_map, valid = normal_angular_error_map(n_pred, gt)
        v = ang_map[valid]
        stats = {
            "mean_deg": float(v.mean()) if v.size else float("nan"),
            "median_deg": float(np.median(v)) if v.size else float("nan"),
            "pct_within_11_25": float((v < 11.25).mean()) if v.size else float("nan"),
            "pct_within_22_5": float((v < 22.5).mean()) if v.size else float("nan"),
            "n_valid": float(int(valid.sum())),
        }
        per_region = region_breakdown(ang_map, valid, pair)
        return MetricResult(
            name=self.name,
            value=stats["median_deg"],
            per_region=per_region,
            diagnostic={
                **stats,
                "variant": self._variant,
                "device": self._device,
                "gt_field": "normals_gt",
                "lower_better": True,
            },
        )

    def render_diagnostics(self, pair: CanonicalPair):
        """Expose GT surface normals next to the predicted normals as an RGB layer.

        ``input`` is the ground-truth normal map, ``output`` is the prediction
        resized onto the GT grid (per-channel bilinear, exactly as the scalar
        angular error resizes it). Both are colour-encoded with ``normals_to_rgb``
        (sky / invalid normals, the zero vector or non-finite, render black).
        """
        import numpy as np
        import torch.nn.functional as F  # noqa: N812

        from gconbench.metrics.diagnostics import (
            HEATMAP,
            NORM_ROBUST_INDEPENDENT,
            RGB,
            DiagnosticBundle,
            DiagnosticLayer,
        )
        from gconbench.utils.paths import resolve_in_data
        from gconbench.viz.colormap import normals_to_rgb

        # vs-GT diagnostic: nothing to show on a pair without ground-truth normals.
        # Return an empty bundle (the diagnostics CLI reads ``bundle.layers`` outside
        # its try/except, so returning ``None`` would crash the whole run).
        if pair.geometry is None or pair.geometry.normals_gt is None:
            return DiagnosticBundle(layers=[])

        gt = np.load(resolve_in_data(pair.geometry.normals_gt.path)).astype(np.float32)  # (H,W,3)
        _, n_pred = self._predict(pair.input)  # (3,h,w)
        n_pred = (
            F.interpolate(
                n_pred[None].float(), size=gt.shape[:2], mode="bilinear", align_corners=False
            )
            .squeeze(0)
            .cpu()
            .numpy()
        )  # (3,H,W)
        layers = [
            DiagnosticLayer(
                name="normals_vs_gt",
                kind=RGB,
                input=normals_to_rgb(gt),  # (H,W,3)
                output=normals_to_rgb(n_pred),  # (3,H,W); normals_to_rgb transposes
                label="Normals: GT vs pred",
                input_label="GT",
                output_label="pred",
            )
        ]
        # Per-pixel angular error (degrees), the exact map the scalar median scores,
        # shown full-frame. normal_angular_error_map already NaNs invalid pixels; skip
        # the layer entirely when nothing is valid (an all-sky crop, which this class
        # anticipates) so we never write a content-free map that reads as "0 deg
        # everywhere". Mirrors the depth path's `if err is not None` guard.
        ang_map, valid = normal_angular_error_map(n_pred, gt)
        if bool(valid.any()):
            ang = ang_map.astype(np.float32)
            layers.append(
                DiagnosticLayer(
                    name="normals_err",
                    kind=HEATMAP,
                    input=ang,
                    output=ang,
                    normalize=NORM_ROBUST_INDEPENDENT,
                    label="Normals: angular error (deg)",
                    input_label="error (deg)",
                    output_label="error (deg)",
                )
            )
        return DiagnosticBundle(layers=layers)
