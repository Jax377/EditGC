"""Synthetic-warp provider: deterministic geometric / photometric calibration edits.

Non-generative and free, like ``_passthrough``, but instead of returning the
input unchanged it applies one deterministic warp (``params["family"]`` at
``params["severity"]``) from :mod:`gconbench.data.renderers.synthwarp`. Geometric
families are the negative controls (geometry broken by a known amount);
photometric families are the positive controls (geometry preserved, appearance
changed). The family and severity ride into the manifest provenance via
``effective_params_json``, so ``gconbench-calibrate separation`` can measure
metric separation and monotonicity against the known knob. Calls no API.
"""

from __future__ import annotations

import numpy as np
from PIL import Image

from gconbench.data.renderers.synthwarp import FAMILY_POLARITY, apply_warp, family_polarity
from gconbench.generation.config import ProviderCfg, RetryCfg
from gconbench.generation.providers import register
from gconbench.generation.providers._base import EditError, EditProvider, EditResult


class SynthWarpProvider:
    """Applies a deterministic synthetic warp to the input image."""

    provider_id = "synthwarp"
    provider_version = "synthwarp/0.1.0"
    # The output is a deterministic transform of the input, so its only
    # meaningful license is the input's (compose_license wraps it).
    model_output_license_label = "synthwarp-deterministic"

    def __init__(self, cfg: ProviderCfg, retry: RetryCfg) -> None:
        self._cfg = cfg
        self._retry = retry

    def edit(self, image: Image.Image, prompt: str, params: dict, *, request_id: str) -> EditResult:
        family = str(params.get("family") or prompt)
        if family not in FAMILY_POLARITY:
            # A typo'd family is a config error, not a transient API hiccup: fail
            # the cell loudly (recorded in failures.jsonl) instead of silently
            # passing the image through and mislabeling it as a control.
            raise EditError(f"unknown synthwarp family {family!r}", transient=False)
        severity = float(params.get("severity", 1.0))
        seed = int(params.get("seed", 0))
        arr = np.asarray(image.convert("RGB"), dtype=np.uint8)
        out = apply_warp(arr, family, severity, seed=seed)
        return EditResult(
            image=Image.fromarray(out, mode="RGB"),
            response_metadata={
                "family": family,
                "severity": f"{severity:.4f}",
                "polarity": family_polarity(family),
            },
            request_id=request_id,
        )


@register("synthwarp")
def _build_synthwarp(cfg: ProviderCfg, retry: RetryCfg) -> EditProvider:
    return SynthWarpProvider(cfg=cfg, retry=retry)
