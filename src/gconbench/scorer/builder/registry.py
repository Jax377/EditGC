"""Name registries of sources and recipes, filled by discovery.

Every module in ``gconbench.scorer.builder.sources`` and ``...recipes`` is imported
on first lookup, and registers itself with :func:`register_source` or
:func:`register_recipe`. New modules need no entry in a shared list.
"""

from __future__ import annotations

import importlib
import pkgutil
from collections.abc import Callable
from dataclasses import dataclass

from gconbench.scorer.builder.core import Recipe

# Violation types used in the training targets (ADR 0002).
VIOLATIONS = ("add", "remove", "duplicate", "move", "stretch", "bend")


@dataclass(frozen=True)
class RecipeSpec:
    name: str
    fn: Recipe
    violation: str | None  # one of VIOLATIONS, or None for content-only / whole-picture


_SOURCES: dict[str, type] = {}
_RECIPES: dict[str, RecipeSpec] = {}
_DISCOVERED = False


def register_source(name: str) -> Callable[[type], type]:
    def deco(cls: type) -> type:
        if name in _SOURCES:
            raise KeyError(f"source already registered: {name!r}")
        _SOURCES[name] = cls
        return cls

    return deco


def register_recipe(name: str, violation: str | None) -> Callable[[Recipe], Recipe]:
    if violation is not None and violation not in VIOLATIONS:
        raise ValueError(f"unknown violation type {violation!r}; known: {VIOLATIONS}")

    def deco(fn: Recipe) -> Recipe:
        if name in _RECIPES:
            raise KeyError(f"recipe already registered: {name!r}")
        _RECIPES[name] = RecipeSpec(name=name, fn=fn, violation=violation)
        return fn

    return deco


def _discover() -> None:
    global _DISCOVERED
    if _DISCOVERED:
        return
    for pkg_name in ("gconbench.scorer.builder.sources", "gconbench.scorer.builder.recipes"):
        pkg = importlib.import_module(pkg_name)
        for mod in pkgutil.iter_modules(pkg.__path__):
            importlib.import_module(f"{pkg_name}.{mod.name}")
    _DISCOVERED = True


def get_source(name: str) -> type:
    _discover()
    if name not in _SOURCES:
        raise KeyError(f"unknown source {name!r}; registered: {sorted(_SOURCES)}")
    return _SOURCES[name]


def get_recipe(name: str) -> RecipeSpec:
    _discover()
    if name not in _RECIPES:
        raise KeyError(f"unknown recipe {name!r}; registered: {sorted(_RECIPES)}")
    return _RECIPES[name]


def source_names() -> list[str]:
    _discover()
    return sorted(_SOURCES)


def recipe_names() -> list[str]:
    _discover()
    return sorted(_RECIPES)
