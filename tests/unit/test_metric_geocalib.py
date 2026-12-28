"""Smoke test for GeoCalib camera-drift metric on CPU."""

from __future__ import annotations

import math

import pytest

pytest.importorskip("geocalib", reason="geocalib not installed")

from gconbench.metrics.base import MetricResult
from gconbench.metrics.calibration import GeoCalibCameraDrift
from gconbench.schema import CanonicalPair


@pytest.mark.heavy
def test_geocalib_camera_drift_finite(synthetic_pair: CanonicalPair) -> None:
    metric = GeoCalibCameraDrift(device="cpu")
    assert metric.requires == frozenset()
    res = metric(synthetic_pair)
    assert isinstance(res, MetricResult)
    assert not res.skipped, res.skip_reason
    assert math.isfinite(res.value)
    assert res.value >= 0.0
    for k in ("vfov_drift_deg", "roll_drift_deg", "pitch_drift_deg"):
        assert math.isfinite(res.diagnostic[k])


@pytest.mark.heavy
def test_geocalib_identity_floor_is_zero(synthetic_pair: CanonicalPair) -> None:
    """metric(X, X) must be ~0: calibrating one image twice has no drift.

    GeoCalib's optimiser is stochastic and consumed the global RNG, so before
    seeding this returned a spurious ~0.08 deg on identical inputs. The seeded,
    warmed-up path makes calibration reproducible, so the identity floor is exact.
    """
    metric = GeoCalibCameraDrift(device="cpu")
    identity = synthetic_pair.model_copy(update={"output": synthetic_pair.input})
    res = metric(identity)
    assert not res.skipped, res.skip_reason
    assert res.value == pytest.approx(0.0, abs=1e-4), f"identity floor not zero: {res.value}"


@pytest.mark.heavy
def test_geocalib_deterministic(synthetic_pair: CanonicalPair) -> None:
    """Same pair, two evaluations, identical value (benchmark reproducibility)."""
    metric = GeoCalibCameraDrift(device="cpu")
    v1 = metric(synthetic_pair).value
    v2 = metric(synthetic_pair).value
    assert v1 == pytest.approx(v2, abs=1e-5), f"non-deterministic: {v1} vs {v2}"
