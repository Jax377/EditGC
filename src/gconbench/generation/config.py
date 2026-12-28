"""Pydantic schema for generation-run YAML configs.

All sub-models use ``extra="forbid"``: unknown keys are validation errors,
matching the canonical-pair schema's strictness.
"""

from __future__ import annotations

from pathlib import Path
from typing import Annotated, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field


class FolderInputCfg(BaseModel):
    model_config = ConfigDict(extra="forbid")

    kind: Literal["folder"]
    root_rel: str
    source_id: str
    source_version: str
    license: str
    glob: str = "*.png"
    limit: int | None = Field(default=None, ge=1)


class ManifestInputCfg(BaseModel):
    model_config = ConfigDict(extra="forbid")

    kind: Literal["manifest"]
    manifest_rel: str
    use_field: Literal["input", "output"] = "input"
    limit: int | None = Field(default=None, ge=1)


InputCfg = Annotated[
    FolderInputCfg | ManifestInputCfg,
    Field(discriminator="kind"),
]


class PresetFilter(BaseModel):
    model_config = ConfigDict(extra="forbid")

    categories: list[str] | None = None
    names: list[str] | None = None
    intensities: list[str] | None = None


class ProviderCfg(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str
    # Vertex AI only: name of the env var holding the GCP project id.
    project_env: str | None = None
    location: str = "global"
    # Vertex AI Provisioned Throughput routing, sent per call as the
    # X-Vertex-AI-LLM-Request-Type header:
    #   "pt_first" -> header omitted: PT first, then auto-spillover to PAYG.
    #   "pt_only"  -> "dedicated": PT only. A 429 means the GSUs are momentarily
    #                 full, so the provider waits (pt_wait_*) and retries on PT
    #                 rather than spilling to on-demand.
    #   "payg"     -> "shared": skip PT entirely (pure pay-as-you-go).
    # None inherits the provider's own default. Nano Banana Pro defaults to
    # "pt_only" and accepts an explicit "payg";
    # "pt_first" is rejected for Pro at build time. Nano Banana 2.1 is locked
    # to "payg". NOTE: a regional `location` bypasses PT and bills on-demand
    # regardless of this header (python-genai#2113); keep `location: global`.
    routing: Literal["pt_first", "pt_only", "payg"] | None = None
    priority_tier: bool = False
    # pt_only: how to wait out a saturation 429. pt_wait_max_retries is the number
    # of wait-and-retry rounds before giving up (the cell is then requeued /
    # recorded, never spilled to on-demand); None (the default) waits
    # INDEFINITELY, so Pro never gives up on the PT order. pt_wait_cap_s caps the
    # exponential backoff (full jitter) between rounds, so it re-probes PT every
    # few seconds once ramped.
    pt_wait_max_retries: int | None = Field(default=None, ge=0)
    pt_wait_cap_s: float = Field(default=10.0, gt=0)
    # OpenAI only: name of the env var holding the API key (default
    # OPENAI_API_KEY) and an optional base-url override (Azure / proxy /
    # gateway). Ignored by the Vertex providers.
    api_key_env: str | None = None
    base_url: str | None = None
    request_timeout_s: float = Field(default=60.0, gt=0)
    default_params: dict = Field(default_factory=dict)


class ConcurrencyCfg(BaseModel):
    model_config = ConfigDict(extra="forbid")

    workers: int = Field(default=8, ge=1)
    per_call_timeout_s: float = Field(default=90.0, gt=0)


class RetryCfg(BaseModel):
    model_config = ConfigDict(extra="forbid")

    max_attempts: int = Field(default=3, ge=1)
    base_ms: int = Field(default=1000, ge=1)
    cap_ms: int = Field(default=5000, ge=1)
    runner_requeue_attempts: int = Field(default=1, ge=0)


class GenerationRunConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    run_id: str
    seed: int = 0
    output_subdir: str = "generated"
    manifest_path: str
    input: InputCfg
    presets_dir: str
    preset_filter: PresetFilter = Field(default_factory=PresetFilter)
    providers: list[ProviderCfg] = Field(..., min_length=1)
    samples_per_cell: int = Field(default=1, ge=1)
    concurrency: ConcurrencyCfg = Field(default_factory=ConcurrencyCfg)
    retry: RetryCfg = Field(default_factory=RetryCfg)


def load_run_config(path: str | Path) -> GenerationRunConfig:
    with open(path, encoding="utf-8") as f:
        raw = yaml.safe_load(f)
    return GenerationRunConfig.model_validate(raw)


__all__ = [
    "ConcurrencyCfg",
    "FolderInputCfg",
    "GenerationRunConfig",
    "InputCfg",
    "ManifestInputCfg",
    "PresetFilter",
    "ProviderCfg",
    "RetryCfg",
    "load_run_config",
]
