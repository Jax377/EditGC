"""Smoke + discrimination test for the CLIP-I appearance metric.

Heavy: loads OpenCLIP ViT-B/32 (weights download once into external/cache).
Skipped when open_clip is unavailable.
"""

from __future__ import annotations

import math

import pytest

pytest.importorskip("open_clip", reason="open_clip not installed")

from gconbench.metrics.base import MetricResult
from gconbench.metrics.clip_image import CLIPImageSimilarity
from gconbench.schema import CanonicalPair


def test_clip_image_similarity_properties() -> None:
    m = CLIPImageSimilarity(device="cpu")
    assert m.requires == frozenset()
    assert m.supported_devices is None
    assert m.name == "clip_image_similarity"


@pytest.mark.heavy
def test_clip_i_identity_higher_than_edit(synthetic_pair: CanonicalPair) -> None:
    m = CLIPImageSimilarity(device="cpu")
    res_edit = m(synthetic_pair)
    assert isinstance(res_edit, MetricResult)
    assert not res_edit.skipped, res_edit.skip_reason
    assert math.isfinite(res_edit.value)
    assert -1.0 <= res_edit.value <= 1.0
    assert res_edit.diagnostic["lower_better"] is False

    # Identical image on both sides -> cosine ~1; and >= the appearance-edited
    # similarity (the metric must respond to an appearance change).
    identical = synthetic_pair.model_copy(update={"output": synthetic_pair.input})
    res_id = m(identical)
    assert res_id.value > 0.99
    assert res_id.value >= res_edit.value
