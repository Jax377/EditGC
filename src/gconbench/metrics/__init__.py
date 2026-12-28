"""Geometric-consistency and appearance metrics.

Each adapter registers itself under a string name via
:func:`gconbench.metrics.registry.register` when its module is imported. Call
:func:`load_all` to import every adapter module so the registry is fully
populated (cheap: backbone/torch imports are deferred to first use).
"""

from __future__ import annotations

import importlib

# Importing an adapter registers its metrics.
_ADAPTER_MODULES = (
    "gconbench.metrics.appearance",
    "gconbench.metrics.dreamsim_metric",
    "gconbench.metrics.clip_image",
    "gconbench.metrics.dino_structure",
    "gconbench.metrics.roma_warp",
    "gconbench.metrics.geowarp",
    "gconbench.metrics.geowarp_v2",
    "gconbench.metrics.geometry_scorer",
    "gconbench.metrics.mllm_judge",
    "gconbench.metrics.fid",
    "gconbench.metrics.perspective",
    "gconbench.metrics.depth",
    "gconbench.metrics.metric3d",
    "gconbench.metrics.calibration",
    "gconbench.metrics.edges",
    "gconbench.metrics.vanishing",
    "gconbench.metrics.met3r",
)


def load_all() -> None:
    """Import every adapter module so all metrics are present in the registry."""
    for mod in _ADAPTER_MODULES:
        importlib.import_module(mod)
