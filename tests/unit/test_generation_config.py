"""Tests for GenerationRunConfig validation."""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml
from pydantic import ValidationError

from gconbench.generation.config import (
    FolderInputCfg,
    GenerationRunConfig,
    ManifestInputCfg,
    load_run_config,
)


def _minimal(input_kind: str = "folder", **overrides) -> dict:
    if input_kind == "folder":
        input_block: dict = {
            "kind": "folder",
            "root_rel": "test_inputs",
            "source_id": "test",
            "source_version": "v1",
            "license": "test",
        }
    else:
        input_block = {
            "kind": "manifest",
            "manifest_rel": "test_run/manifest.jsonl",
        }
    base = {
        "run_id": "test_run",
        "manifest_path": "manifest.jsonl",
        "input": input_block,
        "presets_dir": "configs/generation/prompts",
        "providers": [{"id": "mock_deterministic"}],
    }
    base.update(overrides)
    return base


def test_minimal_folder_cfg_validates() -> None:
    cfg = GenerationRunConfig.model_validate(_minimal())
    assert cfg.run_id == "test_run"
    assert isinstance(cfg.input, FolderInputCfg)
    assert cfg.samples_per_cell == 1
    assert cfg.concurrency.workers == 8
    assert cfg.retry.max_attempts == 3
    assert cfg.retry.runner_requeue_attempts == 1


def test_unknown_top_level_field_rejected() -> None:
    raw = _minimal()
    raw["surprise"] = "boom"
    with pytest.raises(ValidationError):
        GenerationRunConfig.model_validate(raw)


def test_unknown_provider_field_rejected() -> None:
    raw = _minimal()
    raw["providers"][0]["surprise"] = "boom"
    with pytest.raises(ValidationError):
        GenerationRunConfig.model_validate(raw)


def test_manifest_input_discriminator_picks_correct_subclass() -> None:
    cfg = GenerationRunConfig.model_validate(_minimal(input_kind="manifest"))
    assert isinstance(cfg.input, ManifestInputCfg)
    assert cfg.input.use_field == "input"


def test_providers_must_be_non_empty() -> None:
    raw = _minimal()
    raw["providers"] = []
    with pytest.raises(ValidationError):
        GenerationRunConfig.model_validate(raw)


def test_load_run_config_round_trips_yaml(tmp_path: Path) -> None:
    raw = _minimal()
    p = tmp_path / "cfg.yaml"
    p.write_text(yaml.safe_dump(raw))
    cfg = load_run_config(p)
    assert cfg.run_id == "test_run"
    assert isinstance(cfg.input, FolderInputCfg)


def test_config_rejects_nonsensical_bounds() -> None:
    """samples_per_cell: 0 previously produced a green exit-0 run with zero
    cells; max_attempts: 0 turned the retry loop into an AssertionError
    (audit G12/G13)."""
    import pytest
    from pydantic import ValidationError

    from gconbench.generation.config import ConcurrencyCfg, RetryCfg

    with pytest.raises(ValidationError):
        RetryCfg(max_attempts=0)
    with pytest.raises(ValidationError):
        ConcurrencyCfg(workers=0)
    with pytest.raises(ValidationError):
        ConcurrencyCfg(per_call_timeout_s=0)
