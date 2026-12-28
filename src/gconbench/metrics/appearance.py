"""Appearance / perceptual-similarity metrics between input and output.

The two full-reference metrics in this module, SSIM and LPIPS, provide
appearance baselines for the geometry comparison. A change of appearance
can affect them even if the geometry stays fixed.

The pyiqa 0.1.15.post2 distribution includes CC BY-NC-SA 4.0 and NTU S-Lab
terms. See docs/metric-terms.md for the separate LPIPS components.
"""

from __future__ import annotations

import logging
from dataclasses import replace
from typing import ClassVar

from gconbench.metrics._image import load_rgb_tensor_aligned
from gconbench.metrics.base import MetricResult, skip_if_unsupported_device
from gconbench.metrics.registry import register
from gconbench.schema import CanonicalPair
from gconbench.utils.device import resolve_device
from gconbench.utils.torch_state import DEFAULTS, TorchGlobals

_log = logging.getLogger(__name__)


class _PyiqaFullRef:
    """Full-reference pyiqa metric comparing ``output`` against ``input``.

    Subclasses set ``name`` and ``pyiqa_name``. The pyiqa model is created
    lazily on first call (it may download backbone weights) so importing this
    module stays cheap and device choice is deferred to construction.
    """

    requires: ClassVar[frozenset[str]] = frozenset()  # appearance only, no GT
    supported_devices: ClassVar[frozenset[str] | None] = None  # CPU/MPS/CUDA all fine
    backbone_repo: ClassVar[str] = "https://github.com/chaofengc/IQA-PyTorch"
    backbone_license: ClassVar[str] = "pyiqa 0.1.15.post2: CC BY-NC-SA 4.0 and NTU S-Lab 1.0"
    name: ClassVar[str] = ""
    pyiqa_name: ClassVar[str] = ""
    # pyiqa.create_metric sets cudnn.deterministic=True (inference_model.py:46-47),
    # so upstream always scores with it on. Declared so the eval harness applies
    # it on every call (Audit D 5f/5g; measured inert for the values themselves).
    torch_globals: ClassVar[TorchGlobals] = replace(DEFAULTS, cudnn_deterministic=True)

    def __init__(self, device: str | None = None) -> None:
        self._device = resolve_device(device)
        self._model = None

    def _ensure_model(self):
        if self._model is None:
            import pyiqa

            self._model = pyiqa.create_metric(self.pyiqa_name, device=self._device)
        return self._model

    def __call__(self, pair: CanonicalPair) -> MetricResult:
        skip = skip_if_unsupported_device(self.name, self._device, self.supported_devices)
        if skip is not None:
            return skip

        import torch

        model = self._ensure_model()
        ref, x = load_rgb_tensor_aligned(pair.input, pair.output, self._device)
        with torch.no_grad():
            value = float(model(x, ref).detach().cpu().item())
        return MetricResult(
            name=self.name,
            value=value,
            diagnostic={
                "pyiqa_metric": self.pyiqa_name,
                "lower_better": bool(getattr(model, "lower_better", False)),
                "device": self._device,
            },
        )


@register("pyiqa_ssim")
class PyiqaSSIM(_PyiqaFullRef):
    name = "pyiqa_ssim"
    pyiqa_name = "ssim"

    def render_diagnostics(self, pair: CanonicalPair):
        """Expose the per-pixel SSIM dissimilarity map (where structure differs).

        SSIM has a natural spatial form (windowed structural similarity); the
        deep-feature appearance metrics (LPIPS/DISTS/DreamSim) reduce to a global
        scalar with no clean per-pixel decomposition, so SSIM is the appearance
        family's representative spatial diagnostic. The map lights up wherever the
        local structure changed: a texture/relight edit fires it broadly (the
        appearance contamination made visible), a clean geometry edit fires it
        only where structure actually moved.
        """
        import numpy as np
        from skimage.metrics import structural_similarity

        from gconbench.metrics.diagnostics import (
            NORM_FIXED01,
            DiagnosticBundle,
            DiagnosticLayer,
        )

        ref, x = load_rgb_tensor_aligned(pair.input, pair.output, self._device)
        g_in = ref[0].mean(dim=0).detach().cpu().numpy()  # grayscale (H, W) in [0,1]
        g_out = x[0].mean(dim=0).detach().cpu().numpy()
        _score, ssim_map = structural_similarity(g_in, g_out, data_range=1.0, full=True)
        dissim = np.clip(1.0 - ssim_map, 0.0, 1.0).astype(np.float32)
        return DiagnosticBundle(
            layers=[
                DiagnosticLayer(
                    name="ssim_dissim",
                    kind="heatmap",
                    input=dissim,
                    output=dissim,
                    normalize=NORM_FIXED01,
                    label="SSIM dissimilarity (1 - SSIM)",
                )
            ]
        )


@register("pyiqa_lpips")
class PyiqaLPIPS(_PyiqaFullRef):
    name = "pyiqa_lpips"
    pyiqa_name = "lpips"
