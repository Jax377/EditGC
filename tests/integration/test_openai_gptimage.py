"""Live OpenAI GPT Image 2 integration smoke test.

Skipped unless ``OPENAI_API_KEY`` is set in the environment. Hits the real
API: counts as one quality=low GPT Image 2 edit per run (the cheapest tier,
~1 cent at FullHD).
"""

from __future__ import annotations

import os
from pathlib import Path

import pytest
from PIL import Image

from gconbench.generation.config import ProviderCfg, RetryCfg

pytestmark = [pytest.mark.integration, pytest.mark.openai]


@pytest.fixture
def api_key_required() -> None:
    if not os.environ.get("OPENAI_API_KEY"):
        pytest.skip("OPENAI_API_KEY not set; skipping live OpenAI test.")
    pytest.importorskip("openai", reason="openai SDK not installed (extra: cloud)")


def test_gpt_image_2_returns_edited_image(api_key_required: None, tmp_path: Path) -> None:
    from gconbench.generation.providers.openai_gptimage import OpenAIGptImageEditProvider

    provider = OpenAIGptImageEditProvider(
        provider_id="openai_gpt_image_2",
        model_id="gpt-image-2",
        cfg=ProviderCfg(id="openai_gpt_image_2", request_timeout_s=300.0),
        retry=RetryCfg(),
    )
    img = Image.new("RGB", (512, 384), (200, 200, 200))  # 4:3 input
    result = provider.edit(
        img,
        "Re-render the input image with no semantic changes; preserve geometry.",
        {"quality": "low", "size": "FullHD", "aspect_ratio": "match_input_image"},
        request_id="integration_smoke_openai_001",
    )
    assert result.image.mode == "RGB"
    assert result.image.size[0] > 0
    assert result.response_metadata["model_id"] == "gpt-image-2"
    # Output AR should track the 4:3 input within /16 rounding.
    w, h = result.image.size
    assert abs((w / h) - (4 / 3)) / (4 / 3) < 0.05

    out = tmp_path / "gptimage2_out.png"
    result.image.save(out)
    assert out.stat().st_size > 1000
