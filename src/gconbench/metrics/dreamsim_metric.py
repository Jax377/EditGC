"""DreamSim (Fu et al. 2023) perceptual distance between input and output.

DreamSim is a learned perceptual metric tuned to mid-level similarity (layout,
pose, semantic content) rather than low-level pixels, which makes it a useful
appearance/structure baseline alongside LPIPS. Lower = more similar.

License: MIT per the upstream repo (ssundaram21/dreamsim); the packaged dist
records no license field, so verify before redistribution. The ensemble weights
are derivative of DINO (Apache-2.0), CLIP (MIT), and OpenCLIP (MIT).
"""

from __future__ import annotations

import logging
import os
from typing import ClassVar

from gconbench.metrics._image import load_rgb_uint8
from gconbench.metrics.base import MetricResult, skip_if_unsupported_device
from gconbench.metrics.registry import register
from gconbench.schema import CanonicalPair
from gconbench.utils.device import resolve_device
from gconbench.utils.paths import weights_root

_log = logging.getLogger(__name__)


@register("dreamsim")
class DreamSimMetric:
    """DreamSim distance between a pair's input and output."""

    name: ClassVar[str] = "dreamsim"
    requires: ClassVar[frozenset[str]] = frozenset()
    supported_devices: ClassVar[frozenset[str] | None] = None
    backbone_repo: ClassVar[str] = "https://github.com/ssundaram21/dreamsim"
    backbone_license: ClassVar[str] = "MIT (verify upstream)"

    def __init__(
        self,
        device: str | None = None,
        dreamsim_type: str = "ensemble",
        cache_dir: str | None = None,
    ) -> None:
        self._device = resolve_device(device)
        self._type = dreamsim_type
        # Never let dreamsim's default './models' litter the repo. Prefer an
        # explicit cache_dir, then DREAMSIM_CACHE_DIR, then the weights root.
        self._cache_dir = (
            cache_dir or os.environ.get("DREAMSIM_CACHE_DIR") or str(weights_root() / "dreamsim")
        )
        self._model = None
        self._preprocess = None

    def _ensure_model(self):
        if self._model is None:
            from dreamsim import dreamsim

            self._model, self._preprocess = dreamsim(
                pretrained=True,
                device=self._device,
                cache_dir=self._cache_dir,
                dreamsim_type=self._type,
            )
        return self._model, self._preprocess

    def __call__(self, pair: CanonicalPair) -> MetricResult:
        skip = skip_if_unsupported_device(self.name, self._device, self.supported_devices)
        if skip is not None:
            return skip

        import torch
        from PIL import Image

        model, preprocess = self._ensure_model()
        a = preprocess(Image.fromarray(load_rgb_uint8(pair.input))).to(self._device)
        b = preprocess(Image.fromarray(load_rgb_uint8(pair.output))).to(self._device)
        with torch.no_grad():
            value = float(model(a, b).detach().cpu().item())
        return MetricResult(
            name=self.name,
            value=value,
            diagnostic={"dreamsim_type": self._type, "lower_better": True, "device": self._device},
        )
