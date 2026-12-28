"""InputLoader Protocol + InputItem dataclass.

A loader enumerates input images deterministically and yields one
``InputItem`` per image. ``item_id`` is stable across re-runs because it
feeds into the deterministic ``pair_id``.
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass, field
from typing import Protocol, runtime_checkable

from gconbench.schema import ImageRef


@dataclass(frozen=True)
class InputItem:
    item_id: str
    image_ref: ImageRef
    source_id: str
    source_version: str
    license: str
    source_metadata: dict[str, str] = field(default_factory=dict)


@runtime_checkable
class InputLoader(Protocol):
    loader_id: str

    def __iter__(self) -> Iterator[InputItem]: ...

    def __len__(self) -> int: ...


__all__ = ["InputItem", "InputLoader"]
