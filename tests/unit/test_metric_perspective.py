"""Smoke test for the Perspective-Field consistency metric on CPU.

Downloads the PersNet-360Cities weights (~293 MB) once into external/cache.
"""

from __future__ import annotations

import math

import pytest

pytest.importorskip("perspective2d", reason="perspective2d not installed")

from gconbench.metrics.base import MetricResult
from gconbench.metrics.perspective import PerspectiveFieldAPFD
from gconbench.schema import CanonicalPair


@pytest.mark.heavy
def test_perspective_field_apfd_finite(synthetic_pair: CanonicalPair) -> None:
    metric = PerspectiveFieldAPFD(device="cpu")
    assert metric.requires == frozenset()
    res = metric(synthetic_pair)
    assert isinstance(res, MetricResult)
    assert not res.skipped, res.skip_reason
    assert math.isfinite(res.value)
    assert res.value >= 0.0
    assert math.isfinite(res.diagnostic["up_vector_angular_error_deg"])
    assert math.isfinite(res.diagnostic["latitude_mae_deg"])
