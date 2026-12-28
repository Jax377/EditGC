"""Smoke tests for pyiqa full-reference appearance metrics.

Each runs the real backbone on the synthetic on-disk pair and asserts a finite
scalar. Backbone weights (LPIPS/DISTS) download once into external/cache.
"""

from __future__ import annotations

import math

import pytest

pytest.importorskip("pyiqa", reason="pyiqa not installed")

from gconbench.metrics.appearance import PyiqaLPIPS, PyiqaSSIM
from gconbench.metrics.base import MetricResult
from gconbench.schema import CanonicalPair


@pytest.mark.heavy
@pytest.mark.parametrize("cls", [PyiqaSSIM, PyiqaLPIPS])
def test_pyiqa_full_reference_finite(synthetic_pair: CanonicalPair, cls: type) -> None:
    metric = cls(device="cpu")
    assert metric.requires == frozenset()
    res = metric(synthetic_pair)
    assert isinstance(res, MetricResult)
    assert not res.skipped, res.skip_reason
    assert math.isfinite(res.value), f"{cls.__name__} returned non-finite {res.value}"
