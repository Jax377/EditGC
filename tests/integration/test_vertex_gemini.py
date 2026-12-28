"""Live Vertex AI Gemini integration smoke test.

Skipped unless ``GCONBENCH_VERTEX_PROJECT`` is set in the environment.
Hits the real API: counts as one Nano Banana Pro generation per run.
"""

from __future__ import annotations

import os
from pathlib import Path

import pytest
from PIL import Image

from gconbench.generation.config import ProviderCfg, RetryCfg

pytestmark = [pytest.mark.integration, pytest.mark.vertex]


@pytest.fixture
def project_required() -> None:
    if not os.environ.get("GCONBENCH_VERTEX_PROJECT"):
        pytest.skip("GCONBENCH_VERTEX_PROJECT not set; skipping live Vertex AI test.")
    pytest.importorskip("google.genai", reason="google-genai not installed (extra: cloud)")


def test_vertex_pro_returns_edited_image(project_required: None, tmp_path: Path) -> None:
    from gconbench.generation.providers.vertex_gemini import _build_pro

    # Build through the registry factory so it inherits the real Pro default
    # (routing=pt_only): a returned image must therefore have consumed the GSUs.
    provider = _build_pro(ProviderCfg(id="vertex_gemini_nano_banana_pro"), RetryCfg())
    assert provider._routing == "pt_only"
    img = Image.new("RGB", (256, 256), (200, 200, 200))
    result = provider.edit(
        img,
        "Re-emit the input image with no semantic changes.",
        {"image_size": "1K", "aspect_ratio": "match_input_image"},
        request_id="integration_smoke_001",
    )
    assert result.image.mode == "RGB"
    assert result.image.size[0] > 0
    assert result.response_metadata["model_id"] == "gemini-3-pro-image"
    # PT verification: under dedicated routing a success can only have been served
    # by the order. This is the live proof that the GSUs are being consumed.
    assert result.response_metadata["routing"] == "pt_only"
    assert result.response_metadata["traffic_type"] == "PROVISIONED_THROUGHPUT"

    out = tmp_path / "vertex_out.png"
    result.image.save(out)
    assert out.stat().st_size > 1000
