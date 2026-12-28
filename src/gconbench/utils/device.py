"""Device selection: cuda > mps > cpu, with explicit override.

Use :func:`resolve_device` everywhere. Do not write ``device="cuda"`` in metric
code. On Mac, metrics whose backbones lack MPS support should declare narrower
``supported_devices`` and the runner skips them, rather than silently falling
back to CPU.
"""

from __future__ import annotations

import os
from typing import Literal

import torch

Device = Literal["cuda", "mps", "cpu"]
_VALID: frozenset[str] = frozenset(("cuda", "mps", "cpu"))


def resolve_device(override: str | None = None) -> Device:
    """Return the best available device.

    Resolution order:
        1. Explicit ``override`` argument.
        2. ``$GCONBENCH_DEVICE`` environment variable.
        3. ``cuda`` if available.
        4. ``mps`` if available.
        5. ``cpu``.
    """
    chosen = override or os.environ.get("GCONBENCH_DEVICE")
    if chosen:
        chosen = chosen.lower()
        if chosen not in _VALID:
            raise ValueError(
                f"Invalid device override {chosen!r}; expected one of {sorted(_VALID)}"
            )
        # Verify availability up front: an unavailable override would pass the
        # per-metric supported_devices check and then crash on every pair's
        # .to(device), leaving a "completed" run with an all-NaN table.
        if chosen == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("device override 'cuda' requested but CUDA is not available")
        if chosen == "mps" and not torch.backends.mps.is_available():
            raise RuntimeError("device override 'mps' requested but MPS is not available")
        return chosen  # type: ignore[return-value]
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def is_supported(device: str, supported: frozenset[str] | set[str] | None) -> bool:
    """``supported=None`` means the metric runs on every device."""
    if supported is None:
        return True
    return device in supported
