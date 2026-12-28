"""Edit-provider registry.

Add a new provider by writing a module here that calls
``@register("<provider_id>")`` on a factory function with the signature
``(cfg: ProviderCfg, retry: RetryCfg) -> EditProvider``. The provider id is
the value referenced by ``GenerationRunConfig.providers[].id``.
"""

from __future__ import annotations

from collections.abc import Callable

from gconbench.generation.config import ProviderCfg, RetryCfg
from gconbench.generation.providers._base import EditError, EditProvider, EditResult

ProviderFactory = Callable[[ProviderCfg, RetryCfg], EditProvider]

_REGISTRY: dict[str, ProviderFactory] = {}


def register(provider_id: str):
    def decorator(factory: ProviderFactory) -> ProviderFactory:
        if provider_id in _REGISTRY:
            raise ValueError(f"provider already registered: {provider_id!r}")
        _REGISTRY[provider_id] = factory
        return factory

    return decorator


def build_provider(cfg: ProviderCfg, retry: RetryCfg) -> EditProvider:
    if cfg.id not in _REGISTRY:
        raise KeyError(f"unknown provider id {cfg.id!r}; registered: {sorted(_REGISTRY)}")
    return _REGISTRY[cfg.id](cfg, retry)


def all_provider_ids() -> list[str]:
    return sorted(_REGISTRY)


from gconbench.generation.providers import (  # noqa: E402, F401
    _mock,
    _passthrough,
    _synthwarp,
    instructpix2pix,
    local_flux2,
    omnigen2,
    openai_gptimage,
    qwen_image_edit,
    vertex_gemini,
)

__all__ = [
    "EditError",
    "EditProvider",
    "EditResult",
    "ProviderFactory",
    "all_provider_ids",
    "build_provider",
    "register",
]
