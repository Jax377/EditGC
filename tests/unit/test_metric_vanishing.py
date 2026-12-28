"""Verify that the CPU path skips NeurVPS before loading the CUDA extension."""

from __future__ import annotations

import math

from gconbench.metrics.base import MetricResult
from gconbench.metrics.vanishing import NeurVPSVanishingPointConsistency
from gconbench.schema import CanonicalPair


def test_neurvps_callable_skips_or_finite(synthetic_pair: CanonicalPair) -> None:
    metric = NeurVPSVanishingPointConsistency(device="cpu")
    assert metric.requires == frozenset()
    assert metric.supported_devices == frozenset({"cuda"})
    res = metric(synthetic_pair)
    assert isinstance(res, MetricResult)
    # Either it skipped with a reason, or (toolchain present) returned a finite scalar.
    assert (res.skipped and res.skip_reason) or math.isfinite(res.value)
