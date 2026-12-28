"""String-name registry of metrics, for config-driven evaluation.

Usage::

    @register("perspective_field_l2")
    class PerspectiveFieldL2:
        name = "perspective_field_l2"
        requires = frozenset({"perspective_field_gt"})
        supported_devices = None
        def __call__(self, pair): ...
"""

from __future__ import annotations

from collections.abc import Callable

from gconbench.metrics.base import Metric

_REGISTRY: dict[str, type[Metric]] = {}


def register(name: str) -> Callable[[type[Metric]], type[Metric]]:
    """Decorator that registers a Metric class under a string name."""

    def deco(cls: type[Metric]) -> type[Metric]:
        if name in _REGISTRY:
            raise KeyError(f"Metric already registered: {name!r}")
        _REGISTRY[name] = cls
        return cls

    return deco


def get(name: str) -> type[Metric]:
    if name not in _REGISTRY:
        raise KeyError(f"Unknown metric: {name!r}. Registered: {sorted(_REGISTRY)}")
    return _REGISTRY[name]


def all_names() -> list[str]:
    return sorted(_REGISTRY)
