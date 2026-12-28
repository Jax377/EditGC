"""Smoke test for Depth Anything V2 depth-consistency on CPU.

Downloads the Large checkpoint (~1.3 GB) once into external/cache.
"""

from __future__ import annotations

import math

import pytest

pytest.importorskip("transformers", reason="transformers not installed")

from gconbench.metrics.base import MetricResult
from gconbench.metrics.depth import DepthAnythingV2Consistency
from gconbench.schema import CanonicalPair


@pytest.mark.heavy
def test_depth_anything_v2_consistency_finite(synthetic_pair: CanonicalPair) -> None:
    metric = DepthAnythingV2Consistency(device="cpu")
    assert metric.requires == frozenset()
    res = metric(synthetic_pair)
    assert isinstance(res, MetricResult)
    assert not res.skipped, res.skip_reason
    assert math.isfinite(res.value)
    assert res.value >= 0.0
    assert math.isfinite(res.diagnostic["pearson_r"])
