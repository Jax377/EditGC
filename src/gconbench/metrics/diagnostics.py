"""Optional visual-diagnostic capability for metrics.

A geometry metric reduces an input/output pair to one scalar, but it computes a
rich intermediate map on the way there (a depth map, an edge-probability map, a
line-distance field, surface normals, vanishing points). Those maps are what
make the scalar *legible*: seeing ``depth(input)`` next to ``depth(output)``
turns "0.095 nRMSE" into "look how little the depth structure moved".

This module defines the contract a metric *may* implement to expose that map.
It is intentionally separate from :class:`~gconbench.metrics.base.MetricResult`
and from the schema (``CanonicalPair`` is unchanged): a metric that does not
implement ``render_diagnostics`` simply has no visual layer, and scoring is
completely unaffected.

A metric returns a :class:`DiagnosticBundle` of one or more
:class:`DiagnosticLayer` s. Each layer carries an ``input`` and ``output``
payload and declares how to render it:

  - ``heatmap``  payload is an ``H x W`` float ndarray; rendered through Turbo,
                 with input and output sharing one normalization range so the
                 two are directly comparable.
  - ``rgb``      payload is an ``(H, W, 3)`` uint8 array; written as-is (e.g.
                 surface normals already encoded to colour).
  - ``overlay``  payload is a JSON-serializable dict of image-space vectors
                 (lines, points, arrows) the frontend draws on top of the RGB
                 image in image coordinates (so pan/zoom apply).

The offline ``gconbench-diagnostics`` CLI calls ``render_diagnostics`` and
writes the rendered artifacts into the run's viewer cache; the viewer just
serves them. Heavy/GPU work therefore stays out of the viewer process.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Protocol, runtime_checkable

import numpy as np

from gconbench.schema import CanonicalPair

# Render kinds a layer can declare.
HEATMAP = "heatmap"
RGB = "rgb"
OVERLAY = "overlay"
_KINDS = frozenset({HEATMAP, RGB, OVERLAY})

# Heatmap normalization policies.
NORM_ROBUST = "robust"  # shared robust percentile range over input+output
NORM_ROBUST_INDEPENDENT = "robust_independent"  # each side to its own robust range
NORM_FIXED01 = "fixed01"  # values already in [0, 1] (e.g. probabilities)
_NORMS = frozenset({NORM_ROBUST, NORM_ROBUST_INDEPENDENT, NORM_FIXED01})


@dataclass
class DiagnosticLayer:
    """One renderable view a metric exposes for a pair.

    ``input`` / ``output`` payload type depends on ``kind`` (see module doc).
    """

    name: str
    kind: str
    input: Any
    output: Any
    normalize: str = NORM_ROBUST  # heatmap only
    label: str | None = None  # human label for the toggle; defaults to name
    # Per-half labels drawn on the compare view (e.g. "GT" / "pred" for a vs-GT
    # layer). None falls back to the viewer's generic "input" / preset-name labels.
    input_label: str | None = None
    output_label: str | None = None

    def __post_init__(self) -> None:
        if self.kind not in _KINDS:
            raise ValueError(
                f"unknown diagnostic kind {self.kind!r}; expected one of {sorted(_KINDS)}"
            )
        # A typo'd policy would otherwise silently fall through to the shared
        # robust range in the renderer: plausible but wrongly normalized maps.
        if self.normalize not in _NORMS:
            raise ValueError(
                f"unknown normalize policy {self.normalize!r}; expected one of {sorted(_NORMS)}"
            )


@dataclass
class DiagnosticBundle:
    """All visual layers a metric produced for one pair."""

    layers: list[DiagnosticLayer] = field(default_factory=list)


@runtime_checkable
class SupportsDiagnostics(Protocol):
    """Metrics that can render visual diagnostics implement this.

    Detected at runtime with ``isinstance(metric, SupportsDiagnostics)`` or a
    plain ``hasattr(metric, "render_diagnostics")``.
    """

    def render_diagnostics(self, pair: CanonicalPair) -> DiagnosticBundle: ...


def to_float_map(t: Any) -> np.ndarray:
    """Coerce a torch tensor or array-like to a 2-D float32 numpy array.

    Convenience for metric ``render_diagnostics`` implementations whose maps
    come out of a torch forward pass.
    """
    arr = t.detach().cpu().numpy() if hasattr(t, "detach") else np.asarray(t)
    arr = np.asarray(arr, dtype=np.float32)
    return np.squeeze(arr)


__all__ = [
    "HEATMAP",
    "NORM_FIXED01",
    "NORM_ROBUST",
    "NORM_ROBUST_INDEPENDENT",
    "OVERLAY",
    "RGB",
    "DiagnosticBundle",
    "DiagnosticLayer",
    "SupportsDiagnostics",
    "to_float_map",
]
