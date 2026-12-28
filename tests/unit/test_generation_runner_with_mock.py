"""End-to-end runner test using the deterministic mock provider.

No network, no API key. Exercises: matrix fan-out, dry-run, manifest writing,
resume skipping, preset filtering. Heavy enough to catch most integration
bugs without leaving the unit-test tier.
"""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml
from PIL import Image

from gconbench.data.manifest import read_manifest
from gconbench.generation.config import GenerationRunConfig
from gconbench.generation.runner import run_generation


def _write_presets(presets_dir: Path) -> None:
    presets_dir.mkdir(parents=True, exist_ok=True)
    (presets_dir / "p.yaml").write_text(
        yaml.safe_dump(
            {
                "presets": [
                    {
                        "name": "x_pres",
                        "category": "preserving",
                        "intensity": "low",
                        "expected_geometric_change_band": "none",
                        "prompt_text": "preserve",
                    },
                    {
                        "name": "x_chg",
                        "category": "changing",
                        "intensity": "medium",
                        "expected_geometric_change_band": "moderate",
                        "prompt_text": "change",
                    },
                ]
            }
        )
    )


@pytest.fixture
def env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    data = tmp_path / "data"
    runs = tmp_path / "runs"
    data.mkdir()
    runs.mkdir()
    monkeypatch.setenv("GCONBENCH_DATA_ROOT", str(data))
    monkeypatch.setenv("GCONBENCH_RUNS_ROOT", str(runs))
    inputs = data / "ins"
    inputs.mkdir()
    for i in range(3):
        Image.new("RGB", (8, 8), (i * 80, 0, 0)).save(inputs / f"i_{i:02d}.png")
    presets_dir = tmp_path / "presets"
    _write_presets(presets_dir)
    return data, runs, presets_dir


def _cfg(presets_dir: Path) -> GenerationRunConfig:
    return GenerationRunConfig.model_validate(
        {
            "run_id": "rt",
            "manifest_path": "manifest.jsonl",
            "input": {
                "kind": "folder",
                "root_rel": "ins",
                "source_id": "t",
                "source_version": "v1",
                "license": "test",
                "glob": "*.png",
            },
            "presets_dir": str(presets_dir),
            "providers": [{"id": "mock_deterministic"}],
            "concurrency": {"workers": 2, "per_call_timeout_s": 30.0},
        }
    )


def test_dry_run_does_not_write(env) -> None:
    _, _, presets_dir = env
    summary = run_generation(_cfg(presets_dir), dry_run=True)
    # 3 inputs x 2 presets x 1 provider x 1 sample
    assert summary.total_cells == 6
    assert summary.succeeded == 0
    assert not summary.manifest_path.exists()


def test_end_to_end_with_mock(env) -> None:
    data, _, presets_dir = env
    summary = run_generation(_cfg(presets_dir))
    assert summary.succeeded == 6
    assert summary.failed == 0
    assert summary.skipped_resume == 0

    pairs = list(read_manifest(summary.manifest_path))
    assert len(pairs) == 6
    pair_ids = {p.pair_id for p in pairs}
    assert len(pair_ids) == 6

    for p in pairs:
        assert p.pair_kind == "model_edit"
        assert p.license == "model-output-mock|input:test"
        assert (data / p.output.path).exists()
        assert p.provenance["provider_id"] == "mock_deterministic"
        assert p.provenance["preset_name"] in {"x_pres", "x_chg"}


def test_resume_skips_completed_cells(env) -> None:
    _, _, presets_dir = env
    cfg = _cfg(presets_dir)
    s1 = run_generation(cfg)
    assert s1.succeeded == 6

    s2 = run_generation(cfg, resume=True)
    assert s2.skipped_resume == 6
    assert s2.succeeded == 0
    assert s2.failed == 0


def test_filter_excludes_categories(env) -> None:
    _, _, presets_dir = env
    summary = run_generation(_cfg(presets_dir), extra_preset_filter={"category": "preserving"})
    # Only 1 preset survives -> 3 cells
    assert summary.succeeded == 3


def test_no_write_does_not_persist(env) -> None:
    _, _, presets_dir = env
    summary = run_generation(_cfg(presets_dir), no_write=True)
    assert summary.succeeded == 6
    # Manifest path constructed but never written to
    assert not summary.manifest_path.exists()


def _flaky_cfg(presets_dir: Path, *, runner_requeue_attempts: int) -> GenerationRunConfig:
    """Config that uses the transient-once mock with provider retry disabled.

    With ``max_attempts: 1`` the provider does not retry internally, so every
    first call surfaces as a transient EditError. The runner-level requeue
    is the only thing that can rescue these cells.
    """
    return GenerationRunConfig.model_validate(
        {
            "run_id": "rt_flaky",
            "manifest_path": "manifest.jsonl",
            "input": {
                "kind": "folder",
                "root_rel": "ins",
                "source_id": "t",
                "source_version": "v1",
                "license": "test",
                "glob": "*.png",
            },
            "presets_dir": str(presets_dir),
            "providers": [{"id": "mock_transient_once"}],
            "concurrency": {"workers": 2, "per_call_timeout_s": 30.0},
            "retry": {
                "max_attempts": 1,
                "base_ms": 10,
                "cap_ms": 50,
                "runner_requeue_attempts": runner_requeue_attempts,
            },
        }
    )


def test_runner_requeue_rescues_transient_failures(env) -> None:
    _, _, presets_dir = env
    summary = run_generation(_flaky_cfg(presets_dir, runner_requeue_attempts=1))
    assert summary.succeeded == 6
    assert summary.failed == 0


def test_runner_requeue_disabled_keeps_failures(env) -> None:
    _, _, presets_dir = env
    summary = run_generation(_flaky_cfg(presets_dir, runner_requeue_attempts=0))
    assert summary.succeeded == 0
    assert summary.failed == 6
