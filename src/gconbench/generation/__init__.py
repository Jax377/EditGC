"""Image generation pipeline: produce model-edit CanonicalPair manifests.

See ``docs/generation.md`` for the user guide. Example run configs and prompt
presets live under ``configs/generation/``.
"""

from __future__ import annotations

from gconbench.generation.config import GenerationRunConfig, load_run_config
from gconbench.generation.runner import RunSummary, run_generation

__all__ = ["GenerationRunConfig", "RunSummary", "load_run_config", "run_generation"]
