"""gconbench-calibrate CLI dispatch (no heavy backbones loaded)."""

from __future__ import annotations

import pytest

from gconbench.eval import calibrate_cli


def test_separation_missing_manifest_exits(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("GCONBENCH_RUNS_ROOT", str(tmp_path))
    with pytest.raises(SystemExit):
        calibrate_cli.main(["separation", "--run-id", "nope"])


def test_floor_rejects_unknown_source() -> None:
    # The parser (and its choices) build without importing the torch-backed
    # metric classes, which are loaded lazily only when a floor actually runs.
    with pytest.raises(SystemExit):
        calibrate_cli.main(["floor", "--source", "not_a_source"])


def test_no_subcommand_exits() -> None:
    with pytest.raises(SystemExit):
        calibrate_cli.main([])
