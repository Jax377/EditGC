"""Tests for prompt-preset YAML loading."""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from gconbench.generation.presets import load_presets_dir

_REPO_ROOT = Path(__file__).resolve().parents[2]


def _write(path: Path, presets: list[dict]) -> None:
    path.write_text(yaml.safe_dump({"presets": presets}))


def _ok(name: str = "p", **overrides) -> dict:
    base = {
        "name": name,
        "category": "preserving",
        "intensity": "low",
        "expected_geometric_change_band": "none",
        "prompt_text": "do nothing",
    }
    base.update(overrides)
    return base


def test_load_single_preset(tmp_path: Path) -> None:
    _write(tmp_path / "p.yaml", [_ok()])
    out = load_presets_dir(tmp_path)
    assert len(out) == 1
    assert out[0].name == "p"


def test_duplicate_name_across_files_raises(tmp_path: Path) -> None:
    _write(tmp_path / "a.yaml", [_ok(name="dup")])
    _write(tmp_path / "b.yaml", [_ok(name="dup")])
    with pytest.raises(ValueError, match="duplicate preset name"):
        load_presets_dir(tmp_path)


def test_bad_category_raises(tmp_path: Path) -> None:
    _write(tmp_path / "p.yaml", [_ok(category="weird")])
    with pytest.raises(ValueError, match="bad category"):
        load_presets_dir(tmp_path)


def test_bad_intensity_raises(tmp_path: Path) -> None:
    _write(tmp_path / "p.yaml", [_ok(intensity="extreme")])
    with pytest.raises(ValueError, match="bad intensity"):
        load_presets_dir(tmp_path)


def test_missing_field_raises(tmp_path: Path) -> None:
    _write(tmp_path / "p.yaml", [{"name": "x", "category": "preserving"}])
    with pytest.raises(ValueError, match="preset missing fields"):
        load_presets_dir(tmp_path)


def test_unknown_field_raises(tmp_path: Path) -> None:
    raw = _ok()
    raw["surprise"] = "boom"
    _write(tmp_path / "p.yaml", [raw])
    with pytest.raises(ValueError, match="unknown fields"):
        load_presets_dir(tmp_path)


def test_no_yaml_files_raises(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        load_presets_dir(tmp_path)


def test_starter_set_loads_cleanly() -> None:
    """The starter library in configs/generation/prompts/ must parse and load.

    Check category coverage and the minimum count even when presets are disabled.
    """
    out = load_presets_dir(_REPO_ROOT / "configs" / "generation" / "prompts")
    cats = {p.category for p in out}
    # No calibration preset: the metric noise floor (metric(X, X) ~ 0) is a
    # property of the metric, locked hermetically in the metric tests (e.g.
    # test_metric_geocalib.test_geocalib_identity_floor_is_zero), not produced by
    # a generation pass. The library carries only real edits.
    assert cats == {"preserving", "changing"}
    assert len(out) >= 5


CLIP_TOKEN_LIMIT = 77


@pytest.mark.heavy  # downloads the CLIP tokenizer on first run
def test_shipped_prompts_fit_the_clip_token_limit() -> None:
    """Reject prompts that CLIP would truncate beyond the 77-token limit."""
    from transformers import CLIPTokenizer

    tok = CLIPTokenizer.from_pretrained("openai/clip-vit-large-patch14")
    presets = load_presets_dir(_REPO_ROOT / "configs" / "generation" / "prompts")
    over = {
        p.name: len(tok(p.prompt_text)["input_ids"])
        for p in presets
        if len(tok(p.prompt_text)["input_ids"]) > CLIP_TOKEN_LIMIT
    }
    assert not over, (
        f"prompts over CLIP's {CLIP_TOKEN_LIMIT}-token limit (diffusers will silently "
        f"truncate them): {over}"
    )


def test_default_enabled_is_true(tmp_path: Path) -> None:
    _write(tmp_path / "p.yaml", [_ok()])
    out = load_presets_dir(tmp_path)
    assert out[0].enabled is True


def test_explicit_enabled_true_loads(tmp_path: Path) -> None:
    _write(tmp_path / "p.yaml", [_ok(enabled=True)])
    assert load_presets_dir(tmp_path)[0].name == "p"


def test_disabled_preset_is_filtered_out(tmp_path: Path) -> None:
    _write(tmp_path / "p.yaml", [_ok(name="active"), _ok(name="off", enabled=False)])
    out = load_presets_dir(tmp_path)
    names = {p.name for p in out}
    assert names == {"active"}


def test_disabled_name_still_uniqueness_checked(tmp_path: Path) -> None:
    """Disabled preset name still occupies the namespace so re-enable is safe."""
    _write(tmp_path / "a.yaml", [_ok(name="dup", enabled=False)])
    _write(tmp_path / "b.yaml", [_ok(name="dup")])
    with pytest.raises(ValueError, match="duplicate preset name"):
        load_presets_dir(tmp_path)
