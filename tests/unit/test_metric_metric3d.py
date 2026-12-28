"""Check Metric3D diagnostics on CPU and inference with the small ViT model on CUDA."""

from __future__ import annotations

import math

import pytest

from gconbench.metrics.base import MetricResult
from gconbench.metrics.metric3d import (
    Metric3DNormalConsistency,
    Metric3DNormalVsGT,
)
from gconbench.schema import CanonicalPair, Geometry, ImageRef
from gconbench.utils.device import resolve_device

_VARIANT = "metric3d_vit_small"
_HEX = "a" * 64


def _ref() -> ImageRef:
    return ImageRef(path="x.png", sha256=_HEX, height=512, width=512, channels=3, colorspace="sRGB")


def _require_cuda() -> None:
    pytest.importorskip("mmcv", reason="mmcv-lite not installed")
    if resolve_device() != "cuda":
        pytest.skip("Metric3D backbone is CUDA-only; no CUDA device available")


def test_normal_vs_gt_render_diagnostics_without_gt_returns_empty_bundle() -> None:
    # A vs-GT metric has nothing to show on a pair without normals_gt. The guard
    # must return an empty bundle -- not crash on `None.geometry.normals_gt.path`,
    # and not load the (CUDA-only) Metric3D backbone, so this test is hermetic
    # (no torch model, no GPU, no mmcv). Mirrors
    # test_render_diagnostics_without_gt_returns_empty_bundle in test_metric_depth_vs_gt.py.
    pair = CanonicalPair(
        pair_id="p1",
        source_id="t",
        source_version="v1",
        pair_kind="modality",
        input=_ref(),
        output=_ref(),
        geometry=Geometry(),  # no normals_gt
        license="X",
    )
    bundle = Metric3DNormalVsGT(device="cpu").render_diagnostics(pair)
    assert bundle.layers == []


@pytest.mark.gpu
@pytest.mark.heavy
def test_metric3d_normal_consistency_finite(synthetic_pair: CanonicalPair) -> None:
    _require_cuda()
    metric = Metric3DNormalConsistency(device="cuda", variant=_VARIANT)
    res = metric(synthetic_pair)
    assert isinstance(res, MetricResult)
    assert not res.skipped, res.skip_reason
    assert math.isfinite(res.value)
    assert 0.0 <= res.value <= 180.0
