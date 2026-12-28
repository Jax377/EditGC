"""MEt3R multi-view consistency metric (Asim et al. 2025).

MEt3R measures consistency between two views: it runs DUSt3R/MASt3R to get dense
3D point maps, unprojects upscaled DINO (FeatUp) features, renders one view into
the other, and compares feature maps. For this benchmark it scores how
geometrically consistent an edited ``output`` is with its ``input`` view. This
is the comparison metric the thesis positions its own metric against.

Lower = more consistent (cosine feature dissimilarity, the MEt3R default).

MASt3R and the PyTorch3D renderer require CUDA. See SETUP_LOG.md for the
Windows build. On other devices the metric skips the pair. If a backbone
fails, the runner records an error and retries the pair.

MEt3R itself uses MIT. MASt3R has separate checkpoint and training data
conditions, detailed in docs/metric-terms.md.
"""

from __future__ import annotations

from dataclasses import replace
from typing import ClassVar

from gconbench.metrics._image import load_rgb_tensor
from gconbench.metrics.base import MetricResult, skip_if_unsupported_device
from gconbench.metrics.registry import register
from gconbench.schema import CanonicalPair
from gconbench.utils.device import resolve_device
from gconbench.utils.torch_state import DEFAULTS, TorchGlobals


@register("met3r_consistency")
class MEt3RConsistency:
    """MEt3R multi-view consistency between a pair's input and output.

    CUDA-only (DUSt3R + PyTorch3D rendering). On a non-CUDA device, returns a
    skipped result (no silent fallback). A missing or failing backbone
    raises.
    """

    name: ClassVar[str] = "met3r_consistency"
    requires: ClassVar[frozenset[str]] = frozenset()
    supported_devices: ClassVar[frozenset[str] | None] = frozenset({"cuda"})
    backbone_repo: ClassVar[str] = "https://github.com/mohammadasim98/met3r"
    backbone_license: ClassVar[str] = (
        "MIT (MEt3R), CC BY-NC-SA 4.0 and checkpoint conditions (MASt3R)"
    )
    # MASt3R turns matmul TF32 on at import (dust3r/croco/models/croco.py:13), so
    # upstream MEt3R always runs with it on; Audit C's parity was measured there.
    # Declared so the eval harness applies it on every call (Audit D 5e/5g).
    torch_globals: ClassVar[TorchGlobals] = replace(DEFAULTS, matmul_precision="high")

    def __init__(
        self,
        device: str | None = None,
        backbone: str = "mast3r",
        img_size: int = 256,
    ) -> None:
        self._device = resolve_device(device)
        self._backbone = backbone
        self._img_size = img_size
        self._model = None

    def _ensure_model(self):
        if self._model is None:
            import pytorch3d  # noqa: F401 - the hard dependency; fail loudly if absent
            from met3r import MEt3R

            self._model = MEt3R(img_size=self._img_size, backbone=self._backbone).to(self._device)
            self._model.eval()
        return self._model

    def __call__(self, pair: CanonicalPair) -> MetricResult:
        skip = skip_if_unsupported_device(self.name, self._device, self.supported_devices)
        if skip is not None:
            return skip

        import torch
        import torch.nn.functional as F  # noqa: N812

        model = self._ensure_model()
        # Both views must share a square grid (edit outputs often differ in
        # resolution from the input); resize to img_size, then stack as
        # (B, 2, 3, H, W) in [-1, 1].
        size = (self._img_size, self._img_size)

        def _prep(ref):
            t = load_rgb_tensor(ref, self._device)
            if t.shape[-2:] != size:
                t = F.interpolate(t, size=size, mode="bilinear", align_corners=False)
            return t * 2.0 - 1.0

        images = torch.stack([_prep(pair.input), _prep(pair.output)], dim=1)
        with torch.no_grad():
            out = model(images)
        score = out[0] if isinstance(out, (tuple, list)) else out
        value = float(score.float().mean().item())
        return MetricResult(
            name=self.name,
            value=value,
            diagnostic={
                "backbone": self._backbone,
                "device": self._device,
                "lower_better": True,
            },
        )

    def render_diagnostics(self, pair: CanonicalPair):
        """Expose MEt3R's internals: the DINO features it compares + where it fires.

        MEt3R's forward can return the rendered feature maps (``return_projections``:
        view1's upscaled DINO/FeatUp features and view2's features warped into
        view1 via the DUSt3R point map) and the feature-dissimilarity map
        (``return_score_map``). This makes the score legible: the dissimilarity
        heatmap shows WHERE MEt3R reports inconsistency, and the two PCA-RGB
        feature maps show WHAT it compares -- on an appearance-only edit they
        differ everywhere the texture changed even though geometry is held,
        which is why MEt3R tracks appearance. (The 3D point cloud itself needs a
        3D viewer; this surfaces the 2D internals the metric reduces to a scalar.)
        """
        import torch
        import torch.nn.functional as F  # noqa: N812

        from gconbench.metrics.diagnostics import (
            HEATMAP,
            NORM_ROBUST_INDEPENDENT,
            RGB,
            DiagnosticBundle,
            DiagnosticLayer,
            to_float_map,
        )

        model = self._ensure_model()
        size = (self._img_size, self._img_size)

        def _prep(ref):
            t = load_rgb_tensor(ref, self._device)
            if t.shape[-2:] != size:
                t = F.interpolate(t, size=size, mode="bilinear", align_corners=False)
            return t * 2.0 - 1.0

        images = torch.stack([_prep(pair.input), _prep(pair.output)], dim=1)
        with torch.no_grad():
            out = model(
                images,
                return_overlap_mask=True,
                return_score_map=True,
                return_projections=True,
            )
        out = out if isinstance(out, (tuple, list)) else (out,)
        # forward appends in order: overlap mask, score map, projected features.
        _score, mask, score_map, rendering = out[0], out[1], out[2], out[3]

        overlap = to_float_map(mask[0])  # (H, W) in {0,1}: geometrically valid region
        dissim = to_float_map(score_map[0]) * (overlap > 0.5)  # zero the non-overlap fringe
        feats = rendering[0]  # (2, C, H, W): view1 features, view2 warped into view1
        rgb_in, rgb_out = _features_to_pca_rgb(feats[0], feats[1])

        return DiagnosticBundle(
            layers=[
                DiagnosticLayer(
                    name="dino_features",
                    kind=RGB,
                    input=rgb_in,
                    output=rgb_out,
                    label="MEt3R DINO features (PCA-RGB)",
                    input_label="input view",
                    output_label="output warped → input",
                ),
                DiagnosticLayer(
                    name="feature_dissim",
                    kind=HEATMAP,
                    input=dissim,
                    output=dissim,
                    normalize=NORM_ROBUST_INDEPENDENT,
                    label="MEt3R feature dissimilarity (where it fires)",
                ),
            ]
        )


def _features_to_pca_rgb(f_in, f_out):
    """Project two ``(C, H, W)`` feature maps to a shared 3-component PCA RGB.

    Fitting one PCA basis over BOTH maps (and stretching to a shared robust range)
    means equal feature vectors map to equal colours, so the input vs output
    feature maps are directly comparable: drift in colour = drift in the DINO
    features MEt3R compares. Covariance eigendecomposition (CxC) is used rather
    than SVD on the tall (2HW, C) matrix so it stays cheap at 256x256.
    """
    import numpy as np

    a = f_in.detach().cpu().float().numpy()
    b = f_out.detach().cpu().float().numpy()
    c, h, w = a.shape
    feats_a = a.reshape(c, h * w).T  # (HW, C)
    feats_b = b.reshape(c, h * w).T
    stacked = np.concatenate([feats_a, feats_b], axis=0)  # (2HW, C)
    mean = stacked.mean(axis=0, keepdims=True)
    centered = stacked - mean
    cov = centered.T @ centered  # (C, C)
    _evals, evecs = np.linalg.eigh(cov)
    comps = evecs[:, ::-1][:, :3].T  # top-3 principal directions, (3, C)
    proj_a = (feats_a - mean) @ comps.T  # (HW, 3)
    proj_b = (feats_b - mean) @ comps.T
    both = np.concatenate([proj_a, proj_b], axis=0)
    lo = np.percentile(both, 2, axis=0)
    hi = np.percentile(both, 98, axis=0)
    rng = np.maximum(hi - lo, 1e-6)

    def to_rgb(p):
        q = np.clip((p - lo) / rng, 0.0, 1.0)
        return (q.reshape(h, w, 3) * 255.0).astype(np.uint8)

    return to_rgb(proj_a), to_rgb(proj_b)
