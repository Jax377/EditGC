"""Identity passthrough provider: the free, non-generative calibration floor.

Returns the input image unchanged, so the resulting CanonicalPair is
``(I_in, I_in)`` (output PNG is a lossless re-encode, so decoded pixels are
bit-identical to the input). Every geometry metric must then score exactly 0
and every appearance metric its perfect-match value, which establishes the
metric noise floor independent of any generative model. This is distinct from
the *generative* floor (how much Nano Banana perturbs geometry when asked to
change nothing), which is measured by a normal NB call on a no-op prompt.

Costs nothing and calls no API. Run it only on the ``calibration`` preset.
"""

from __future__ import annotations

from PIL import Image

from gconbench.generation.config import ProviderCfg, RetryCfg
from gconbench.generation.providers import register
from gconbench.generation.providers._base import EditProvider, EditResult


class PassthroughProvider:
    """Returns the input image unchanged (identity edit)."""

    provider_id = "passthrough"
    provider_version = "passthrough/0.1.0"
    # The output is the input, so its only meaningful license is the input's;
    # compose_license wraps this as "identity-passthrough|input:<input-license>".
    model_output_license_label = "identity-passthrough"

    def __init__(self, cfg: ProviderCfg, retry: RetryCfg) -> None:
        self._cfg = cfg
        self._retry = retry

    def edit(
        self,
        image: Image.Image,
        prompt: str,
        params: dict,
        *,
        request_id: str,
    ) -> EditResult:
        # Copy so downstream writes cannot mutate the runner's source image.
        return EditResult(
            image=image.convert("RGB").copy(),
            response_metadata={
                "passthrough": "true",
                "input_size": f"{image.size[0]}x{image.size[1]}",
            },
            request_id=request_id,
        )


@register("passthrough")
def _build_passthrough(cfg: ProviderCfg, retry: RetryCfg) -> EditProvider:
    return PassthroughProvider(cfg=cfg, retry=retry)
