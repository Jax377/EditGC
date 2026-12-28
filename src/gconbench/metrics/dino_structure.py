"""Structure distance from DINOv2 patch self-similarity.

Resize each image to 224 x 224, extract its 16 x 16 grid of patch tokens and
compute the cosine similarity of each pair of tokens. The score is the root
mean square difference between the two self-similarity matrices. Changes
in local contrast under relighting can also change the score.

This is a variant of Splice (Tumanyan et al., CVPR 2022) and PIE-Bench
(Ju et al., ICLR 2024). They use final attention keys of DINOv1 ViT-B/8
and mean squared error. We use DINOv2 tokens, ImageNet normalization
and the square root of that error. The scores are on different scales.
See docs/metric_fidelity.md for the implementation check.

Backbone: DINOv2 (facebook/dinov2-small), Apache-2.0. Weights download on first use.
"""

from __future__ import annotations

from typing import ClassVar

import numpy as np

from gconbench.metrics._image import load_rgb_uint8
from gconbench.metrics.base import MetricResult, skip_if_unsupported_device
from gconbench.metrics.registry import register
from gconbench.schema import CanonicalPair
from gconbench.utils.device import resolve_device


@register("dino_structure_distance")
class DINOStructureDistance:
    """DINO-ViT self-similarity structure distance between input and output."""

    name: ClassVar[str] = "dino_structure_distance"
    requires: ClassVar[frozenset[str]] = frozenset()
    supported_devices: ClassVar[frozenset[str] | None] = None  # CPU/MPS/CUDA all fine
    backbone_repo: ClassVar[str] = "https://github.com/facebookresearch/dinov2"
    backbone_license: ClassVar[str] = "Apache-2.0 (DINOv2)"
    model_id: ClassVar[str] = "facebook/dinov2-small"

    def __init__(self, device: str | None = None) -> None:
        self._device = resolve_device(device)
        self._model = None
        self._proc = None

    def _ensure_model(self):
        if self._model is None:
            from transformers import AutoImageProcessor, AutoModel

            self._model = AutoModel.from_pretrained(self.model_id).to(self._device).eval()
            self._proc = AutoImageProcessor.from_pretrained(self.model_id)
        return self._model, self._proc

    def _self_sim(self, ref) -> np.ndarray:
        """Patch-token self-similarity matrix (T, T) for one image."""
        import torch
        from PIL import Image

        model, proc = self._ensure_model()
        img = Image.fromarray(load_rgb_uint8(ref))
        # Whole-image square resize to 224 (fixed 16x16 patch grid). The HF
        # processor DEFAULT (shortest-edge 256 -> center crop 224) silently
        # discarded ~1/3 of a 3:2 frame's width, contradicting this metric's
        # whole-image contract; Audit C measured score shifts of -2.5..-14.7%
        # from the crop (docs/metric_fidelity.md).
        inputs = proc(
            images=img,
            do_resize=True,
            size={"height": 224, "width": 224},
            do_center_crop=False,
            return_tensors="pt",
        ).to(self._device)
        with torch.no_grad():
            out = model(**inputs)
        tokens = out.last_hidden_state[0, 1:]  # drop CLS -> (T, C)
        tokens = torch.nn.functional.normalize(tokens, dim=-1)
        sim = (tokens @ tokens.T).detach().cpu().numpy().astype(np.float32)
        return sim

    def __call__(self, pair: CanonicalPair) -> MetricResult:
        skip = skip_if_unsupported_device(self.name, self._device, self.supported_devices)
        if skip is not None:
            return skip

        s_in = self._self_sim(pair.input)
        s_out = self._self_sim(pair.output)

        diff = s_in - s_out
        rms = float(np.sqrt(np.mean(diff**2)))
        a, b = s_in.ravel(), s_out.ravel()
        cos = float((a @ b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-8))
        return MetricResult(
            name=self.name,
            value=rms,
            diagnostic={
                "structure_rms": rms,
                "self_sim_cosine": cos,
                "one_minus_cos": 1.0 - cos,
                "n_tokens": int(s_in.shape[0]),
                "backbone": self.model_id,
                "device": self._device,
                "lower_better": True,
            },
        )

    def render_diagnostics(self, pair: CanonicalPair):
        """Per-patch structure-change heatmap: how much each patch's relational
        row changed between input and output, reshaped to the ViT patch grid.

        Lights up where the layout moved; a pure recolor/relight stays dark. Both
        halves show the same map (the metric is a single paired quantity)."""
        from gconbench.metrics.diagnostics import (
            NORM_ROBUST_INDEPENDENT,
            DiagnosticBundle,
            DiagnosticLayer,
        )

        s_in = self._self_sim(pair.input)
        s_out = self._self_sim(pair.output)
        per_patch = np.abs(s_in - s_out).mean(axis=1)  # (T,)
        side = round(np.sqrt(per_patch.shape[0]))
        grid = per_patch[: side * side].reshape(side, side).astype(np.float32)
        return DiagnosticBundle(
            layers=[
                DiagnosticLayer(
                    name="structure_change",
                    kind="heatmap",
                    input=grid,
                    output=grid,
                    normalize=NORM_ROBUST_INDEPENDENT,
                    label="DINO structure change",
                )
            ]
        )
