"""Smoke test for DreamSim on CPU.

Uses the single-backbone ``dino_vitb16`` variant to keep the download and the
CPU forward light; the adapter defaults to the full ensemble in production.
"""

from __future__ import annotations

import math

import pytest

pytest.importorskip("dreamsim", reason="dreamsim not installed")

from gconbench.metrics.base import MetricResult
from gconbench.metrics.dreamsim_metric import DreamSimMetric
from gconbench.schema import CanonicalPair


@pytest.mark.heavy
def test_dreamsim_finite(synthetic_pair: CanonicalPair) -> None:
    metric = DreamSimMetric(device="cpu", dreamsim_type="dino_vitb16")
    res = metric(synthetic_pair)
    assert isinstance(res, MetricResult)
    assert not res.skipped, res.skip_reason
    assert math.isfinite(res.value)
