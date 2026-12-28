"""Dense correspondence / warp consistency (RoMa).

A geometry-preserving edit should leave every pixel where it was: the dense
input->output correspondence should be a near-identity warp in co-visible regions.
RoMa (Edstedt et al., "RoMa: Robust Dense Feature Matching", CVPR 2024) estimates
a dense warp + per-pixel certainty using DINOv2 features, so it is appearance-
robust (a recolor should still map each pixel to its true location, unlike raw
optical flow whose brightness-constancy assumption is violated by recolor/relight).
This is the one video/3D-derived axis that transfers to a same-viewpoint edit; it
is distinct from MEt3R, which reports a 3D feature-reprojection scalar rather than
an explicit 2D deformation field.

Value = certainty-weighted mean displacement magnitude of the input->output warp
over ALL pixels of the A->B half, in the normalized [-1,1] coordinates of the
560x560 square RoMa resamples each image to (one unit = W/2 native px along x,
H/2 along y, so the value is anisotropic on non-square inputs). It is a global
weighted mean, not a mean over the confident region: a pair with no confident
pixel still returns a finite value (measured median 0.97 on such cells; see
Audit D in docs/metric_fidelity.md), unlike geowarp_consistency, which returns
NaN + saturated. Lower = pixels stayed in place. Whether it is appearance-robust
on real relights is verified on the benchmark, not assumed.

Backbone: RoMa (romatch, MIT) + DINOv2. Weights download on first use. CUDA
strongly recommended (CPU is very slow), so declared CUDA-only like MEt3R.
"""

from __future__ import annotations

from typing import ClassVar

from gconbench.metrics._image import load_rgb_uint8
from gconbench.metrics.base import MetricResult, skip_if_unsupported_device
from gconbench.metrics.registry import register
from gconbench.schema import CanonicalPair
from gconbench.utils.device import resolve_device

_CERT_THRESH = 0.5


@register("roma_warp_consistency")
class RoMaWarpConsistency:
    """Dense input->output warp displacement (near-identity if geometry preserved)."""

    name: ClassVar[str] = "roma_warp_consistency"
    requires: ClassVar[frozenset[str]] = frozenset()
    supported_devices: ClassVar[frozenset[str] | None] = frozenset({"cuda"})
    backbone_repo: ClassVar[str] = "https://github.com/Parskatt/RoMa"
    backbone_license: ClassVar[str] = "MIT (romatch); DINOv2 Apache-2.0"

    def __init__(self, device: str | None = None) -> None:
        self._device = resolve_device(device)
        self._model = None

    def _ensure_model(self):
        if self._model is None:
            from romatch import roma_indoor

            # Indoor (ScanNet) checkpoint: benchmark scenes are indoor rooms;
            # the README quick-start uses roma_outdoor (MegaDepth), an equally
            # official variant. Audit C measured the choice: outdoor moves the
            # score -54..-5% on 4 pairs with rank order preserved
            # (docs/metric_fidelity.md).
            model = roma_indoor(device=self._device)
            # Coarse 560 warp, skipping the 864 refinement pass (upstream
            # default upsample_preds=True): sufficient signal at ~3x speed;
            # Audit C measured -25..+2% vs the refined warp, rank preserved.
            model.upsample_preds = False
            self._model = model
        return self._model

    def _match(self, ref_a, ref_b):
        """Symmetric RoMa warp and certainty for the pair: (1, H, 2W, 4) and (1, H, 2W).

        The single call into ``romatch`` for this metric and its subclasses.
        Process-global numerics flags (TF32 etc.) are the eval harness's job,
        see ``gconbench.utils.torch_state``; this wrapper computes at whatever
        state it is called under, exactly like the upstream API.
        """
        import torch
        from PIL import Image

        model = self._ensure_model()
        im_a = Image.fromarray(load_rgb_uint8(ref_a))
        im_b = Image.fromarray(load_rgb_uint8(ref_b))
        with torch.no_grad():
            return model.match(im_a, im_b, device=self._device)

    def _warp(self, ref_a, ref_b):
        """certainty-weighted mean displacement magnitude of the A->B warp, plus stats."""
        import torch

        warp, cert = self._match(ref_a, ref_b)
        w = warp.shape[2] // 2
        ab = warp[0, :, :w, :]  # (H, W, 4): [..,:2] src-A coords, [..,2:] matched-B coords ([-1,1])
        c = cert[0, :, :w]  # (H, W) certainty
        disp = ab[..., 2:] - ab[..., :2]
        mag = torch.linalg.norm(disp, dim=-1)  # (H, W)
        wsum = c.sum() + 1e-8
        mean_disp = float((mag * c).sum() / wsum)
        # non-rigidity: certainty-weighted std of displacement components (a pure
        # rigid shift has ~0 std; warping/melting raises it)
        mean_d = (disp * c[..., None]).sum(dim=(0, 1)) / wsum
        var = ((disp - mean_d) ** 2 * c[..., None]).sum(dim=(0, 1)) / wsum
        non_rigidity = float(torch.sqrt(var.sum()))
        coverage = float((c > _CERT_THRESH).float().mean())
        return mean_disp, non_rigidity, coverage, mag.detach().cpu(), c.detach().cpu()

    def __call__(self, pair: CanonicalPair) -> MetricResult:
        skip = skip_if_unsupported_device(self.name, self._device, self.supported_devices)
        if skip is not None:
            return skip
        mean_disp, non_rigidity, coverage, _, _ = self._warp(pair.input, pair.output)
        return MetricResult(
            name=self.name,
            value=mean_disp,
            diagnostic={
                "mean_displacement": mean_disp,
                "non_rigidity": non_rigidity,
                "certainty_coverage": coverage,
                "device": self._device,
                "lower_better": True,
            },
        )

    def render_diagnostics(self, pair: CanonicalPair):
        """Heatmap of per-pixel input->output displacement magnitude (where pixels moved)."""
        from gconbench.metrics.diagnostics import (
            NORM_ROBUST_INDEPENDENT,
            DiagnosticBundle,
            DiagnosticLayer,
            to_float_map,
        )

        _, _, _, mag, _ = self._warp(pair.input, pair.output)
        grid = to_float_map(mag)
        return DiagnosticBundle(
            layers=[
                DiagnosticLayer(
                    name="warp_displacement",
                    kind="heatmap",
                    input=grid,
                    output=grid,
                    normalize=NORM_ROBUST_INDEPENDENT,
                    label="RoMa warp displacement",
                )
            ]
        )
