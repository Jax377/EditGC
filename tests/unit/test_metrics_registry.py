"""Tests for the metric registry."""

from __future__ import annotations

import pytest

from gconbench.metrics import registry
from gconbench.metrics.base import MetricResult


class _DummyMetric:
    name = "dummy"
    requires = frozenset()
    supported_devices = None

    def __call__(self, pair):  # pragma: no cover - exercised by runner tests later
        return MetricResult(name=self.name, value=0.0)


def test_register_and_get() -> None:
    registry._REGISTRY.pop("dummy_test_one", None)

    @registry.register("dummy_test_one")
    class _M(_DummyMetric):
        name = "dummy_test_one"

    assert registry.get("dummy_test_one") is _M
    assert "dummy_test_one" in registry.all_names()


def test_double_register_errors() -> None:
    registry._REGISTRY.pop("dummy_test_two", None)

    @registry.register("dummy_test_two")
    class _M(_DummyMetric):
        pass

    with pytest.raises(KeyError):
        registry.register("dummy_test_two")(_DummyMetric)


def test_unknown_metric_errors() -> None:
    with pytest.raises(KeyError):
        registry.get("does_not_exist")
