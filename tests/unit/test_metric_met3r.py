"""Check the MEt3R device gate on CPU and the optional CUDA path."""

from __future__ import annotations

import math

import pytest

from gconbench.metrics.base import MetricResult
from gconbench.metrics.met3r import MEt3RConsistency
from gconbench.schema import CanonicalPair
from gconbench.utils.device import resolve_device


def test_met3r_contract_skips_on_cpu(synthetic_pair: CanonicalPair) -> None:
    # CPU is unsupported, so this returns a skip without loading any model
    # (keeps the contract test cheap and VRAM-free; the real run is below).
    metric = MEt3RConsistency(device="cpu")
    assert metric.requires == frozenset()
    assert metric.supported_devices == frozenset({"cuda"})
    res = metric(synthetic_pair)
    assert isinstance(res, MetricResult)
    assert res.skipped and res.skip_reason


@pytest.mark.gpu
@pytest.mark.heavy
def test_met3r_runs_on_cuda(synthetic_pair: CanonicalPair) -> None:
    pytest.importorskip("met3r", reason="met3r not installed")
    pytest.importorskip("pytorch3d", reason="pytorch3d not installed")
    if resolve_device() != "cuda":
        pytest.skip("MEt3R is CUDA-only; no CUDA device available")
    # Free VRAM held by other CUDA backbones' module-level caches (e.g. Metric3D)
    # so MEt3R has room when the whole suite runs in one process.
    import gc

    import torch

    from gconbench.metrics import metric3d

    metric3d._BACKBONE_CACHE.clear()
    gc.collect()
    torch.cuda.empty_cache()

    res = MEt3RConsistency(device="cuda")(synthetic_pair)
    assert not res.skipped, res.skip_reason
    assert math.isfinite(res.value)
