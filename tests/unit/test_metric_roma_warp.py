"""Smoke + identity test for the RoMa dense-warp consistency metric.

Heavy + CUDA-only: loads RoMa + DINOv2 (weights download once). Skipped without
romatch or without CUDA (the metric is declared CUDA-only, like MEt3R).
"""

from __future__ import annotations

import math

import pytest
import torch

from gconbench.metrics.base import MetricResult
from gconbench.metrics.roma_warp import RoMaWarpConsistency
from gconbench.schema import CanonicalPair


def test_roma_warp_properties() -> None:
    m = RoMaWarpConsistency(device="cpu")
    assert m.requires == frozenset()
    assert m.supported_devices == frozenset({"cuda"})
    assert m.name == "roma_warp_consistency"


def test_roma_warp_skips_on_cpu(synthetic_pair: CanonicalPair) -> None:
    """CUDA-only: on CPU it must skip cleanly with a reason."""
    res = RoMaWarpConsistency(device="cpu")(synthetic_pair)
    assert res.skipped and res.skip_reason


@pytest.mark.heavy
@pytest.mark.skipif(not torch.cuda.is_available(), reason="RoMa is CUDA-only")
def test_roma_warp_identity(synthetic_pair: CanonicalPair) -> None:
    pytest.importorskip("romatch", reason="romatch not installed")
    m = RoMaWarpConsistency(device="cuda")
    res = m(synthetic_pair)
    assert isinstance(res, MetricResult)
    assert not res.skipped, res.skip_reason
    assert math.isfinite(res.value) and res.value >= 0.0
    # identical image on both sides -> near-identity warp (~0 displacement)
    identical = synthetic_pair.model_copy(update={"output": synthetic_pair.input})
    res_id = m(identical)
    assert res_id.value < 0.02
    assert res.value >= res_id.value - 1e-6


def test_roma_median_forward_mask(synthetic_pair: CanonicalPair, monkeypatch) -> None:
    """Same D as for RoMa v2, including ties, empty masks and direction."""
    from gconbench.metrics import registry
    from gconbench.metrics.geowarp import RoMaMedianDisplacement
    from gconbench.viewer.metric_info import METRIC_INFO

    metric = RoMaMedianDisplacement(device="cpu")
    assert registry.get("roma_median_displacement") is type(metric)
    assert METRIC_INFO[metric.name].lower_better
    assert metric(synthetic_pair).skipped
    # Substitute a CPU fixture for the backbone, leaving the device guard intact.
    monkeypatch.setattr(metric, "supported_devices", frozenset({"cpu"}))
    warp = torch.zeros(1, 1, 8, 4)
    warp[0, 0, :4, 2] = torch.tensor([0.0, 0.75, 0.25, 0.0])
    cert = torch.tensor([[[0.5, 0.95, 0.51, 0.2, 1.0, 1.0, 1.0, 1.0]]])
    monkeypatch.setattr(metric, "_match", lambda *_: (warp, cert))
    result = metric(synthetic_pair)
    assert not result.skipped and result.value == 0.25
    assert result.diagnostic["certainty_coverage"] == 0.5
    cert[:, :, :4] = 0.5
    result = metric(synthetic_pair)
    assert math.isnan(result.value) and result.diagnostic["saturated"]
