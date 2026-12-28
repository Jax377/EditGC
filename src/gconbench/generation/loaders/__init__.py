"""Input-loader registry.

Add a new loader by writing a module here that calls
``@register("<kind>")`` on a factory function. ``<kind>`` must match the
``kind:`` discriminator in ``GenerationRunConfig.input``.
"""

from __future__ import annotations

from collections.abc import Callable

from gconbench.generation.config import InputCfg
from gconbench.generation.loaders._base import InputItem, InputLoader

LoaderFactory = Callable[[InputCfg], InputLoader]

_REGISTRY: dict[str, LoaderFactory] = {}


def register(kind: str):
    def decorator(factory: LoaderFactory) -> LoaderFactory:
        if kind in _REGISTRY:
            raise ValueError(f"loader kind already registered: {kind!r}")
        _REGISTRY[kind] = factory
        return factory

    return decorator


def build_loader(cfg: InputCfg) -> InputLoader:
    if cfg.kind not in _REGISTRY:
        raise KeyError(f"unknown loader kind {cfg.kind!r}; registered: {sorted(_REGISTRY)}")
    return _REGISTRY[cfg.kind](cfg)


def all_loader_kinds() -> list[str]:
    return sorted(_REGISTRY)


from gconbench.generation.loaders import folder, manifest  # noqa: E402, F401

__all__ = [
    "InputItem",
    "InputLoader",
    "LoaderFactory",
    "all_loader_kinds",
    "build_loader",
    "register",
]
