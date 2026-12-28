"""Tests for CanonicalPair construction in pair_builder.

Covers: pair_id determinism, output sha256 matches written bytes, license is
composite, all provenance values are strings (the schema enforces
``dict[str, str]`` so non-string values would raise at validation time, but
the runtime check guards against silent regressions in the dict construction).
"""

from __future__ import annotations

from pathlib import Path

import pytest
from PIL import Image

from gconbench.generation.loaders._base import InputItem
from gconbench.generation.pair_builder import (
    BuiltPair,
    build_pair,
    cell_pair_id,
    compose_license,
)
from gconbench.generation.presets import PromptPreset
from gconbench.generation.providers._base import EditResult
from gconbench.schema import CanonicalPair, ImageRef
from gconbench.utils.hashing import sha256_file


class _StubProvider:
    provider_id = "stub_provider"
    provider_version = "stub/0.1.0"
    model_output_license_label = "model-output-stub"


@pytest.fixture
def env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    data = tmp_path / "data"
    data.mkdir()
    (data / "ins").mkdir()
    Image.new("RGB", (32, 32), (0, 200, 0)).save(data / "ins" / "in.png")
    monkeypatch.setenv("GCONBENCH_DATA_ROOT", str(data))
    return data


def _stub_item() -> InputItem:
    return InputItem(
        item_id="ins/in.png",
        image_ref=ImageRef(
            path="ins/in.png",
            sha256="a" * 64,
            height=32,
            width=32,
            channels=3,
            colorspace="sRGB",
        ),
        source_id="testdata",
        source_version="v0",
        license="user-supplied",
    )


def _stub_preset() -> PromptPreset:
    return PromptPreset(
        name="repaint_test",
        category="preserving",
        prompt_text="recolor green to blue",
        intensity="low",
        expected_geometric_change_band="none",
    )


def _stub_edit_result() -> EditResult:
    return EditResult(
        image=Image.new("RGB", (32, 32), (0, 0, 200)),
        response_metadata={"k": "v", "model": "stub"},
        request_id="r1",
    )


def test_compose_license_format() -> None:
    assert compose_license("CC-BY-4.0", "model-output-vertexai") == (
        "model-output-vertexai|input:CC-BY-4.0"
    )


def test_cell_pair_id_deterministic() -> None:
    item = _stub_item()
    preset = _stub_preset()
    a = cell_pair_id(item=item, provider=_StubProvider(), preset=preset, sample_idx=0)
    b = cell_pair_id(item=item, provider=_StubProvider(), preset=preset, sample_idx=0)
    assert a == b
    assert cell_pair_id(item=item, provider=_StubProvider(), preset=preset, sample_idx=1) != a


def test_build_pair_writes_file_and_validates(env: Path) -> None:
    item = _stub_item()
    preset = _stub_preset()
    out_rel = "generated/stub_provider/test_run/repaint_test/ins__in.png__s00.png"
    built = build_pair(
        item=item,
        preset=preset,
        provider=_StubProvider(),
        sample_idx=0,
        edit_result=_stub_edit_result(),
        output_rel=out_rel,
        run_id="test_run",
        effective_params={"image_size": "1K", "aspect_ratio": "match_input_image"},
        loader_id="folder",
        model_output_license_label="model-output-stub",
    )

    assert isinstance(built, BuiltPair)
    assert built.output_abs_path.exists()
    assert built.output_abs_path == env / out_rel

    pair = built.pair
    assert isinstance(pair, CanonicalPair)
    assert pair.pair_kind == "model_edit"
    assert pair.output.path == out_rel
    assert pair.license == "model-output-stub|input:user-supplied"
    assert pair.input == item.image_ref
    assert pair.output.sha256 == sha256_file(built.output_abs_path)

    for k, v in pair.provenance.items():
        assert isinstance(k, str)
        assert isinstance(v, str), f"provenance[{k!r}] = {v!r} is not a string"

    assert pair.provenance["preset_name"] == "repaint_test"
    assert pair.provenance["preset_category"] == "preserving"
    assert pair.provenance["provider_id"] == "stub_provider"
    assert pair.provenance["loader_id"] == "folder"
    assert pair.provenance["sample_idx"] == "0"
    assert pair.provenance["request_id"] == "r1"


def test_build_pair_inherits_scene_key_from_item(env: Path) -> None:
    """A capture's scene_key (carried by the manifest loader into
    source_metadata) is written into the edit's provenance, so an edit groups
    into the same scene as the GT / real-variant pair it was seeded from."""
    item = InputItem(
        item_id="ins/in.png",
        image_ref=_stub_item().image_ref,
        source_id="holicity",
        source_version="v1",
        license="Non-commercial research",
        source_metadata={"scene_key": "holicity/crop123"},
    )
    built = build_pair(
        item=item,
        preset=_stub_preset(),
        provider=_StubProvider(),
        sample_idx=0,
        edit_result=_stub_edit_result(),
        output_rel="generated/stub_provider/r/p/x__s00.png",
        run_id="r",
        effective_params={},
        loader_id="manifest",
        model_output_license_label="model-output-stub",
    )
    assert built.pair.provenance["scene_key"] == "holicity/crop123"


def test_build_pair_omits_scene_key_for_flat_seeds(env: Path) -> None:
    """A flat-seed item carries no scene_key, so the edit has none either (scene
    grouping falls back to the input path)."""
    built = build_pair(
        item=_stub_item(),
        preset=_stub_preset(),
        provider=_StubProvider(),
        sample_idx=0,
        edit_result=_stub_edit_result(),
        output_rel="generated/stub_provider/r/p/x__s00.png",
        run_id="r",
        effective_params={},
        loader_id="folder",
        model_output_license_label="model-output-stub",
    )
    assert "scene_key" not in built.pair.provenance


def test_build_pair_sample_idx_changes_pair_id(env: Path) -> None:
    common = dict(
        item=_stub_item(),
        preset=_stub_preset(),
        provider=_StubProvider(),
        edit_result=_stub_edit_result(),
        run_id="r",
        effective_params={},
        loader_id="folder",
        model_output_license_label="model-output-stub",
    )
    a = build_pair(
        sample_idx=0,
        output_rel="generated/stub_provider/r/p/x__s00.png",
        **common,
    )
    b = build_pair(
        sample_idx=1,
        output_rel="generated/stub_provider/r/p/x__s01.png",
        **common,
    )
    assert a.pair.pair_id != b.pair.pair_id
