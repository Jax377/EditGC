"""Smoke test for the PiDiNet edge-consistency metric on CPU.

Requires the PiDiNet clone under external/clones/pidinet (skips otherwise) and
downloads the table5 weights from the HF Annotators mirror once.
"""

from __future__ import annotations

import math

import pytest

from gconbench.utils.paths import external_root

if not (external_root() / "clones" / "pidinet" / "models" / "pidinet.py").exists():
    pytest.skip("PiDiNet clone not present", allow_module_level=True)

from gconbench.metrics.base import MetricResult
from gconbench.metrics.edges import PiDiNetEdgeConsistency
from gconbench.schema import CanonicalPair


@pytest.mark.heavy
def test_pidinet_edge_consistency_finite(synthetic_pair: CanonicalPair) -> None:
    metric = PiDiNetEdgeConsistency(device="cpu")
    assert metric.requires == frozenset()
    res = metric(synthetic_pair)
    assert isinstance(res, MetricResult)
    assert not res.skipped, res.skip_reason
    assert math.isfinite(res.value)
    assert res.value >= 0.0
    assert math.isfinite(res.diagnostic["pearson_r"])
    assert 0.0 <= res.diagnostic["edge_iou_at_0.5"] <= 1.0
