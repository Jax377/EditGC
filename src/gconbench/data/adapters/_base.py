"""Base protocol for source-dataset adapters.

An adapter reads a native dataset on disk and emits ``CanonicalPair`` rows.
Adapters are read-only: they do not generate or transform images. Generative
pipelines that produce pairs from 3D assets live under
``gconbench.data.renderers`` instead.
"""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path
from typing import Protocol, runtime_checkable

from gconbench.schema import CanonicalPair


@runtime_checkable
class SourceAdapter(Protocol):
    """Protocol every dataset adapter implements."""

    source_id: str  # snake-case, e.g. "hypersim"
    source_version: str  # upstream release tag or commit
    license: str  # label from DATA_LICENSES.md

    def __init__(self, root: Path) -> None: ...

    def pairs(self) -> Iterator[CanonicalPair]:
        """Yield every CanonicalPair the source produces. Lazy."""
        ...
