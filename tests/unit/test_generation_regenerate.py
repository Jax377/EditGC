"""Regeneration of viewer-flagged cells (the flag-and-retrigger loop).

Uses the deterministic mock provider (no network). Verifies that
``regenerate_flagged`` re-runs ONLY the flagged pair_ids, overwrites their
outputs, and collapses the manifest to one row per id (no duplicate pair_ids),
leaving unflagged cells untouched.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import yaml
from PIL import Image

from gconbench.data.manifest import dedupe_manifest_keep_last, read_manifest
from gconbench.generation.config import GenerationRunConfig
from gconbench.generation.runner import (
    load_regen_flags,
    regenerate_flagged,
    run_generation,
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
    presets_dir.mkdir()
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


def _write_flags(runs: Path, run_id: str, pair_ids: list[str]) -> Path:
    """Write a viewer-style regen_flags.json (dict keyed by pair_id)."""
    flags = {
        pid: {"provider_id": "mock_deterministic", "preset_name": "x_chg", "reason": "bad"}
        for pid in pair_ids
    }
    path = runs / run_id / "regen_flags.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(flags), encoding="utf-8")
    return path


def test_regenerate_only_flagged_cell(env) -> None:
    data, runs, presets_dir = env
    cfg = _cfg(presets_dir)
    run_generation(cfg)
    pairs = list(read_manifest(runs / "rt" / "manifest.jsonl"))
    assert len(pairs) == 6
    target = pairs[0].pair_id

    flag_path = _write_flags(runs, "rt", [target])
    summary = regenerate_flagged(cfg, flag_path)

    # Only the one flagged cell re-ran.
    assert summary.succeeded == 1
    # Manifest collapsed back to 6 unique rows (the regenerated row replaced the
    # stale one; no duplicate pair_ids).
    after = list(read_manifest(runs / "rt" / "manifest.jsonl"))
    assert len(after) == 6
    assert len({p.pair_id for p in after}) == 6
    assert target in {p.pair_id for p in after}
    assert (data / dict((p.pair_id, p.output.path) for p in after)[target]).exists()


def test_regenerate_unknown_pair_id_is_a_noop(env) -> None:
    _, runs, presets_dir = env
    cfg = _cfg(presets_dir)
    run_generation(cfg)
    flag_path = _write_flags(runs, "rt", ["deadbeef_not_a_real_pair_id"])
    summary = regenerate_flagged(cfg, flag_path)
    # Nothing matched -> nothing regenerated, no crash.
    assert summary.succeeded == 0
    assert len(list(read_manifest(runs / "rt" / "manifest.jsonl"))) == 6


def test_regenerate_empty_flags_is_a_noop(env) -> None:
    _, runs, presets_dir = env
    cfg = _cfg(presets_dir)
    run_generation(cfg)
    flag_path = _write_flags(runs, "rt", [])
    summary = regenerate_flagged(cfg, flag_path)
    assert summary.succeeded == 0


def test_load_regen_flags_accepts_dict_and_list(tmp_path: Path) -> None:
    d = tmp_path / "d.json"
    d.write_text(json.dumps({"a": {}, "b": {}}), encoding="utf-8")
    assert load_regen_flags(d) == {"a", "b"}
    lst = tmp_path / "l.json"
    lst.write_text(json.dumps(["a", "b"]), encoding="utf-8")
    assert load_regen_flags(lst) == {"a", "b"}
    with pytest.raises(FileNotFoundError):
        load_regen_flags(tmp_path / "missing.json")


def test_dedupe_manifest_keep_last(env) -> None:
    _, runs, presets_dir = env
    cfg = _cfg(presets_dir)
    run_generation(cfg)
    mpath = runs / "rt" / "manifest.jsonl"
    # Simulate an appended duplicate (what a regen does before dedupe).
    original = mpath.read_text(encoding="utf-8")
    first_line = original.splitlines()[0]
    with mpath.open("a", encoding="utf-8", newline="\n") as f:
        f.write(first_line + "\n")
    assert len(list(read_manifest(mpath))) == 7
    written = dedupe_manifest_keep_last(mpath)
    assert written == 6
    assert len({p.pair_id for p in read_manifest(mpath)}) == 6
