"""CLIP image-to-image similarity (CLIP-I) appearance metric.

CLIP-I (cosine similarity of CLIP image embeddings between input and output) is
the de-facto *semantic-identity* metric in image-editing evaluation: it is
reported across InstructPix2Pix, MagicBrush, PIE-Bench, ImagenHub and most
editing papers as the measure of "how much the depicted content/identity is
preserved". Our appearance panel already covers pixel/structural (SSIM),
low-level deep-perceptual (LPIPS, DISTS) and human-aligned perceptual (DreamSim,
a DINO+CLIP ensemble); CLIP-I adds the single most commonly reported raw
semantic-similarity number, which the panel otherwise lacks.

It is an *appearance* baseline, not a geometry metric: a geometry-preserving
restyle should still score "far" here (lower CLIP-I), in contrast to the
geometry-consistency metrics. Higher = more semantically similar.

Backbone: OpenCLIP ViT-B/32 (OpenAI weights). License: open_clip is MIT; the
OpenAI CLIP weights are MIT. Weights download to the HF/torch cache on first use.
"""

from __future__ import annotations

from typing import ClassVar

from gconbench.metrics._image import load_rgb_uint8
from gconbench.metrics.base import MetricResult, skip_if_unsupported_device
from gconbench.metrics.registry import register
from gconbench.schema import CanonicalPair
from gconbench.utils.device import resolve_device


@register("clip_image_similarity")
class CLIPImageSimilarity:
    """Cosine similarity of OpenCLIP image embeddings (CLIP-I) between in/out."""

    name: ClassVar[str] = "clip_image_similarity"
    requires: ClassVar[frozenset[str]] = frozenset()  # appearance only, no GT
    supported_devices: ClassVar[frozenset[str] | None] = None  # CPU/MPS/CUDA all fine
    backbone_repo: ClassVar[str] = "https://github.com/mlfoundations/open_clip"
    backbone_license: ClassVar[str] = "MIT (open_clip + OpenAI CLIP weights)"
    model_name: ClassVar[str] = "ViT-B-32"
    pretrained: ClassVar[str] = "openai"

    def __init__(self, device: str | None = None) -> None:
        self._device = resolve_device(device)
        self._model = None
        self._preprocess = None

    def _ensure_model(self):
        if self._model is not None:
            return self._model, self._preprocess
        import open_clip

        # OpenAI CLIP weights were trained with QuickGELU; without force_quick_gelu
        # open_clip builds the model with plain GELU and warns of a mismatch,
        # silently producing slightly-wrong embeddings. Force it to match.
        model, _, preprocess = open_clip.create_model_and_transforms(
            self.model_name, pretrained=self.pretrained, force_quick_gelu=True
        )
        self._model = model.to(self._device).eval()
        self._preprocess = preprocess
        return self._model, self._preprocess

    def _embed(self, ref, model, preprocess):
        import torch
        from PIL import Image

        img = Image.fromarray(load_rgb_uint8(ref))
        x = preprocess(img).unsqueeze(0).to(self._device)
        with torch.no_grad():
            feat = model.encode_image(x)
            feat = feat / (feat.norm(dim=-1, keepdim=True) + 1e-8)
        return feat

    def __call__(self, pair: CanonicalPair) -> MetricResult:
        skip = skip_if_unsupported_device(self.name, self._device, self.supported_devices)
        if skip is not None:
            return skip

        import torch

        model, preprocess = self._ensure_model()
        f_in = self._embed(pair.input, model, preprocess)
        f_out = self._embed(pair.output, model, preprocess)
        cos = float(torch.sum(f_in * f_out).clamp(-1.0, 1.0).item())
        return MetricResult(
            name=self.name,
            value=cos,
            diagnostic={
                "clip_model": f"{self.model_name}/{self.pretrained}",
                "lower_better": False,  # higher cosine = more semantically similar
                "device": self._device,
            },
        )
