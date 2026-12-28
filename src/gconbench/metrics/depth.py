"""Depth-consistency metrics.

Family: monocular depth prediction agreement between input and output. A
geometry-preserving edit should yield a depth map with the same *structure* as
the input, up to the global scale/shift ambiguity inherent to affine-invariant
monocular depth. So the metric predicts depth on both images, affine-aligns the
output depth to the input depth by least squares, and reports the normalized
RMSE of the residual (plus Pearson correlation as a diagnostic). Lower = more
consistent depth structure.

Backbones:
    - depth_anything_v2_consistency: Depth Anything V2 (Yang et al. 2024).
    - Metric3D v2 depth lives in :mod:`gconbench.metrics.metric3d`.

Depth Anything V2 LARGE checkpoint is **CC-BY-NC-4.0** (non-commercial); the
code is Apache-2.0 and the Small checkpoint is Apache-2.0. Large is wired up as
the best model per policy; see SETUP_LOG.md (substitute candidate).
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Any, ClassVar

from gconbench.metrics._image import load_rgb_uint8
from gconbench.metrics.base import MetricResult, skip_if_unsupported_device
from gconbench.metrics.registry import register
from gconbench.schema import CanonicalPair
from gconbench.utils.device import resolve_device

if TYPE_CHECKING:
    import numpy as np

_log = logging.getLogger(__name__)
_EPS = 1e-8


def affine_invariant_consistency(depth_a, depth_b) -> dict[str, float]:
    """Compare two (relative) depth maps up to a global scale + shift.

    Aligns ``depth_b`` to ``depth_a`` by least-squares ``s*b + t ≈ a``, then
    returns ``nrmse`` (RMSE of the residual normalized by std of ``a``, so it is
    scale-invariant), Pearson ``r``, and the fitted ``scale``/``shift``. Shared
    by every relative-depth backbone (Depth Anything, Metric3D, ...).
    """
    import torch
    import torch.nn.functional as F  # noqa: N812

    a = depth_a.detach().float()
    b = depth_b.detach().float()
    if b.shape != a.shape:
        b = F.interpolate(
            b[None, None], size=a.shape[-2:], mode="bilinear", align_corners=False
        ).squeeze()
    a = a.flatten()
    b = b.flatten()
    design = torch.stack([b, torch.ones_like(b)], dim=1)  # (N, 2)
    sol = torch.linalg.lstsq(design, a.unsqueeze(1)).solution.squeeze(1)
    scale, shift = sol[0], sol[1]
    if float(scale.item()) < 0.0:
        # A negative scale means the best affine fit INVERTS depth_b (near/far
        # flipped). That is a geometry inversion, not consistency; rewarding it
        # with a small residual would score a depth-inverted edit as good.
        # Clamp to the best non-negative-scale fit, the constant predictor
        # (scale=0, shift=mean(a)), which yields nrmse ~= 1: no shared
        # structure.
        scale = torch.zeros_like(scale)
        shift = a.mean()
    aligned = scale * b + shift
    rmse = torch.sqrt(torch.mean((aligned - a) ** 2))
    nrmse = float((rmse / (a.std() + _EPS)).item())
    a_c, b_c = a - a.mean(), b - b.mean()
    pearson = float(((a_c * b_c).sum() / (a_c.norm() * b_c.norm() + _EPS)).item())
    return {
        "nrmse": nrmse,
        "pearson_r": pearson,
        "affine_scale": float(scale.item()),
        "affine_shift": float(shift.item()),
    }


def _align_pred_depth(pred, gt, align_space: str):
    """Affine-fit ``pred`` to ``gt`` and return the full aligned depth map.

    Returns ``(pred_depth_full, valid_mask, scale, shift)`` where
    ``pred_depth_full`` is in meters over the whole grid, or ``None`` when fewer
    than 2 valid GT pixels. The single source of truth for the alignment shared
    by the scalar metric and the per-region error map.
    """
    import numpy as np

    mask = np.isfinite(gt) & (gt > 0.0) & np.isfinite(pred)
    if int(mask.sum()) < 2:
        return None
    # Max-depth fence: drop GT pixels beyond a robust far depth before fitting and
    # scoring. HoliCity's CAD depth has a sparse, unreliable extreme tail (one crop
    # ran to ~1 km while its 99th percentile was ~120 m); both the GT and any
    # monocular estimator are untrustworthy out there, and in disparity space those
    # are exactly the pixels whose aligned disparity collapses to <= 0 and inverts to
    # ~1e8 m. A Tukey far-out fence (q3 + 3*IQR) sits at ~max on a light-tailed scene
    # (so well-behaved crops and small fixtures keep every pixel and a perfect
    # prediction still scores 0) and only bites genuine outliers: standard max-depth
    # capping, made parameter-light. Without it the HoliCity floor read ~5e4.
    gv = gt[mask]
    q1, q3 = np.percentile(gv, 25), np.percentile(gv, 75)
    cap = float(q3 + 3.0 * (q3 - q1))
    mask = mask & (gt <= cap)
    if int(mask.sum()) < 2:
        return None

    p = pred[mask]
    target = (1.0 / gt[mask]) if align_space == "disparity" else gt[mask]
    design = np.stack([p, np.ones_like(p)], axis=1)
    sol, *_ = np.linalg.lstsq(design, target, rcond=None)
    scale, shift = float(sol[0]), float(sol[1])
    aligned_full = scale * pred + shift
    if align_space == "disparity":
        pred_depth_full = 1.0 / np.clip(aligned_full, _EPS, None)
    else:
        pred_depth_full = np.clip(aligned_full, _EPS, None)
    # Clamp the recovered depth into the trusted (fenced) range. Even within the fence
    # the disparity->depth inversion can drive a far pixel's aligned disparity to <= 0,
    # and ``1 / clip(., _EPS)`` then explodes it to ~1e8 m. Capping to ``[min, max]`` of
    # the kept GT bounds it; a perfect prediction already lies in that range, so its
    # score is unchanged. Only the depth-space error (AbsRel/RMSE/delta1) is affected;
    # the disparity-space nRMSE/Pearson read ``aligned`` directly.
    gt_kept = gt[mask]
    pred_depth_full = np.clip(pred_depth_full, float(gt_kept.min()), float(gt_kept.max()))
    return pred_depth_full, mask, scale, shift


def depth_abs_error_map(pred, gt, align_space: str = "disparity"):
    """Per-pixel ``|pred_depth - gt|`` (meters) after affine alignment, plus mask.

    Invalid pixels are NaN. For per-region breakdown; reuses the metric's exact
    alignment so the regional means are consistent with the scalar AbsRel.
    """
    import numpy as np

    pred = np.asarray(pred, dtype=np.float64)
    gt = np.asarray(gt, dtype=np.float64)
    res = _align_pred_depth(pred, gt, align_space)
    if res is None:
        return None, np.zeros(gt.shape, dtype=bool)
    pred_depth_full, mask, _, _ = res
    err = np.where(mask, np.abs(pred_depth_full - gt), np.nan)
    return err, mask


def depth_error_vs_gt(
    pred: np.ndarray, gt: np.ndarray, align_space: str = "disparity"
) -> dict[str, float]:
    """Error of a relative-depth prediction against metric GT, scale+shift aligned.

    ``pred`` and ``gt`` are ``(H, W)`` arrays on the SAME grid (the caller
    resizes ``pred`` to ``gt`` first). ``gt`` carries NaN / non-positive sky or
    invalid pixels, which are masked out, and an outlier far tail beyond a robust
    max-depth fence (see :func:`_align_pred_depth`), which is excluded before
    fitting and scoring. Affine-invariant backbones (Depth Anything, Marigold) only
    recover depth up to a global scale+shift, so we fit ``s*pred + t`` to the GT by
    least squares before scoring:

      - ``align_space="disparity"``: the prediction is treated as proportional to
        disparity (Depth Anything's relative output), fitted to ``1/gt``, then
        inverted back to depth for the error. This is the MiDaS-style protocol.
      - ``align_space="depth"``: the prediction is fitted directly to ``gt``
        (use for backbones whose output is affine-related to metric depth).

    Reports AbsRel, RMSE, delta1 (in meters), plus the alignment-space nRMSE and
    Pearson r. NumPy only, so it unit-tests without a backbone or GPU.
    """
    import numpy as np

    pred = np.asarray(pred, dtype=np.float64)
    gt = np.asarray(gt, dtype=np.float64)
    if pred.shape != gt.shape:
        raise ValueError(f"pred {pred.shape} and gt {gt.shape} must match; resize pred first")

    res = _align_pred_depth(pred, gt, align_space)
    if res is None:
        n = int((np.isfinite(gt) & (gt > 0.0) & np.isfinite(pred)).sum())
        return {
            "absrel": float("nan"),
            "rmse": float("nan"),
            "delta1": float("nan"),
            "nrmse": float("nan"),
            "pearson_r": float("nan"),
            "affine_scale": float("nan"),
            "affine_shift": float("nan"),
            "n_valid": float(n),
        }

    pred_depth_full, mask, scale, shift = res
    n = int(mask.sum())
    p = pred[mask]
    g = gt[mask]
    target = (1.0 / g) if align_space == "disparity" else g
    aligned = scale * p + shift
    pred_depth = pred_depth_full[mask]

    absrel = float(np.mean(np.abs(pred_depth - g) / g))
    rmse = float(np.sqrt(np.mean((pred_depth - g) ** 2)))
    ratio = np.maximum(pred_depth / g, g / pred_depth)
    delta1 = float(np.mean(ratio < 1.25))
    resid = aligned - target
    nrmse = float(np.sqrt(np.mean(resid**2)) / (np.std(target) + _EPS))
    pc, tc = p - p.mean(), target - target.mean()
    denom = float(np.linalg.norm(pc) * np.linalg.norm(tc) + _EPS)
    pearson = float((pc * tc).sum() / denom)
    return {
        "absrel": absrel,
        "rmse": rmse,
        "delta1": delta1,
        "nrmse": nrmse,
        "pearson_r": pearson,
        "affine_scale": scale,
        "affine_shift": shift,
        "n_valid": float(n),
    }


@register("depth_anything_v2_consistency")
class DepthAnythingV2Consistency:
    """Scale-invariant depth-structure consistency via Depth Anything V2."""

    name: ClassVar[str] = "depth_anything_v2_consistency"
    requires: ClassVar[frozenset[str]] = frozenset()  # predicts on both images
    supported_devices: ClassVar[frozenset[str] | None] = None  # CPU works (slow)
    backbone_repo: ClassVar[str] = "https://github.com/DepthAnything/Depth-Anything-V2"
    backbone_license: ClassVar[str] = "CC-BY-NC-4.0 (Large ckpt); Apache-2.0 (code/Small ckpt)"
    model_id: ClassVar[str] = "depth-anything/Depth-Anything-V2-Large-hf"

    def __init__(self, device: str | None = None, model_id: str | None = None) -> None:
        self._device = resolve_device(device)
        self._model_id = model_id or self.model_id
        self._proc = None
        self._model = None

    def _ensure_model(self):
        if self._model is None:
            from transformers import AutoImageProcessor, AutoModelForDepthEstimation

            self._proc = AutoImageProcessor.from_pretrained(self._model_id)
            self._model = (
                AutoModelForDepthEstimation.from_pretrained(self._model_id).eval().to(self._device)
            )
        return self._proc, self._model

    def _predict_depth(self, ref):
        import torch
        from PIL import Image

        proc, model = self._ensure_model()
        img = Image.fromarray(load_rgb_uint8(ref))
        inputs = proc(images=img, return_tensors="pt").to(self._device)
        with torch.no_grad():
            out = model(**inputs)
        return out.predicted_depth[0]  # (H, W)

    def __call__(self, pair: CanonicalPair) -> MetricResult:
        skip = skip_if_unsupported_device(self.name, self._device, self.supported_devices)
        if skip is not None:
            return skip

        depth_in = self._predict_depth(pair.input)
        depth_out = self._predict_depth(pair.output)
        stats = affine_invariant_consistency(depth_in, depth_out)
        diagnostic: dict[str, Any] = {
            **stats,
            "model_id": self._model_id,
            "device": self._device,
            "lower_better": True,
        }
        return MetricResult(name=self.name, value=stats["nrmse"], diagnostic=diagnostic)

    def render_diagnostics(self, pair: CanonicalPair):
        """Expose predicted depth maps as a heatmap layer.

        Reuses the same ``_predict_depth`` forward the score is built from.
        Depth is affine-invariant (arbitrary per-image scale), so each side is
        normalized to its own robust range, the metric compares *structure*,
        not absolute values, and so does the picture.
        """
        from gconbench.metrics.diagnostics import (
            NORM_ROBUST_INDEPENDENT,
            DiagnosticBundle,
            DiagnosticLayer,
            to_float_map,
        )

        d_in = to_float_map(self._predict_depth(pair.input))
        d_out = to_float_map(self._predict_depth(pair.output))
        return DiagnosticBundle(
            layers=[
                DiagnosticLayer(
                    name="depth",
                    kind="heatmap",
                    input=d_in,
                    output=d_out,
                    normalize=NORM_ROBUST_INDEPENDENT,
                    label="Depth",
                )
            ]
        )


@register("depth_anything_v2_vs_gt")
class DepthAnythingV2VsGT(DepthAnythingV2Consistency):
    """Depth Anything V2 prediction error against ground-truth depth.

    Estimator-vs-GT diagnostic, not an edit metric: it predicts depth on
    ``pair.input`` and compares to ``pair.geometry.depth_gt`` (the dataset's true
    depth), scale+shift aligned in disparity space. The reported AbsRel over a GT
    set is the backbone's noise floor: the smallest depth change the
    ``depth_anything_v2_consistency`` metric can resolve. Reuses the exact
    ``_predict_depth`` forward of the consistency metric, so the same
    preprocessing applies. ``requires`` makes the runner skip pairs without GT.
    """

    name: ClassVar[str] = "depth_anything_v2_vs_gt"
    requires: ClassVar[frozenset[str]] = frozenset({"depth_gt"})
    align_space: ClassVar[str] = "disparity"  # Depth Anything outputs relative/disparity-like

    def __call__(self, pair: CanonicalPair) -> MetricResult:
        skip = skip_if_unsupported_device(self.name, self._device, self.supported_devices)
        if skip is not None:
            return skip

        import numpy as np
        import torch.nn.functional as F  # noqa: N812

        from gconbench.utils.paths import resolve_in_data

        gt = np.squeeze(np.load(resolve_in_data(pair.geometry.depth_gt.path))).astype(np.float32)
        pred = self._predict_depth(pair.input)  # torch (H, W), backbone resolution
        pred_r = (
            F.interpolate(
                pred[None, None].float(), size=gt.shape, mode="bilinear", align_corners=False
            )
            .squeeze()
            .cpu()
            .numpy()
        )
        from gconbench.metrics._regions import region_breakdown

        stats = depth_error_vs_gt(pred_r, gt, align_space=self.align_space)
        err_map, valid = depth_abs_error_map(pred_r, gt, self.align_space)
        per_region = region_breakdown(err_map, valid, pair) if err_map is not None else None
        diagnostic: dict[str, Any] = {
            **stats,
            "align_space": self.align_space,
            "model_id": self._model_id,
            "device": self._device,
            "gt_field": "depth_gt",
            "lower_better": True,
        }
        return MetricResult(
            name=self.name, value=stats["absrel"], per_region=per_region, diagnostic=diagnostic
        )

    def _aligned_pred_depth(self, pred_map, gt):
        """Predicted depth aligned + GT-range-clamped (the exact map the error is on).

        Reuses ``_align_pred_depth`` so the rendered prediction is identical to the
        depth the scalar AbsRel scores, including the far-pixel clamp that keeps the
        disparity->depth inversion from exploding to ~1e8 m in the heatmap.
        """
        import numpy as np

        res = _align_pred_depth(
            np.asarray(pred_map, dtype=np.float64),
            np.asarray(gt, dtype=np.float64),
            self.align_space,
        )
        if res is None:
            return np.full(np.shape(gt), np.nan, dtype=np.float64)
        return res[0]

    def render_diagnostics(self, pair: CanonicalPair):
        """Expose GT depth next to the aligned prediction as a shared-range heatmap.

        ``input`` is the ground-truth depth (sky/invalid NaN renders dark),
        ``output`` is the prediction aligned to it. A shared robust range means
        equal depths map to equal colours, so the error is visible directly.
        """
        import numpy as np
        import torch.nn.functional as F  # noqa: N812

        from gconbench.metrics.diagnostics import (
            NORM_ROBUST,
            NORM_ROBUST_INDEPENDENT,
            DiagnosticBundle,
            DiagnosticLayer,
        )
        from gconbench.utils.paths import resolve_in_data

        # vs-GT diagnostic: nothing to show on a pair without ground-truth depth.
        # Return an empty bundle (the diagnostics CLI reads ``bundle.layers`` outside
        # its try/except, so returning ``None`` would crash the whole run).
        if pair.geometry is None or pair.geometry.depth_gt is None:
            return DiagnosticBundle(layers=[])

        gt = np.squeeze(np.load(resolve_in_data(pair.geometry.depth_gt.path))).astype(np.float32)
        pred = self._predict_depth(pair.input)
        pred_r = (
            F.interpolate(
                pred[None, None].float(), size=gt.shape, mode="bilinear", align_corners=False
            )
            .squeeze()
            .cpu()
            .numpy()
        )
        gt_display = np.where(np.isfinite(gt) & (gt > 0), gt, np.nan).astype(np.float32)
        layers = [
            DiagnosticLayer(
                name="depth_vs_gt",
                kind="heatmap",
                input=gt_display,
                output=self._aligned_pred_depth(pred_r, gt),
                normalize=NORM_ROBUST,
                label="Depth: GT vs pred",
                input_label="GT",
                output_label="pred",
            )
        ]
        # Explicit error map: |aligned pred - GT| in metres, so the deviation is shown
        # directly instead of left for the eye to difference. Same map full-frame
        # (both halves), with an independent robust range so the error sets its own
        # colour scale. Invalid / sky pixels are NaN and render dark.
        err, _ = depth_abs_error_map(pred_r, gt, self.align_space)
        if err is not None:
            err = err.astype(np.float32)
            layers.append(
                DiagnosticLayer(
                    name="depth_err",
                    kind="heatmap",
                    input=err,
                    output=err,
                    normalize=NORM_ROBUST_INDEPENDENT,
                    label="Depth: |pred-GT| (m)",
                    input_label="error (m)",
                    output_label="error (m)",
                )
            )
        return DiagnosticBundle(layers=layers)
