"""Tests for the manifest input loader."""

from __future__ import annotations

from pathlib import Path

import pytest

from gconbench.data.manifest import write_manifest
from gconbench.generation.config import ManifestInputCfg
from gconbench.generation.loaders.manifest import ManifestInputLoader
from gconbench.schema import CanonicalPair


@pytest.fixture
def setup(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    runs = tmp_path / "runs"
    monkeypatch.setenv("GCONBENCH_RUNS_ROOT", str(runs))
    return runs


def test_yields_input_field_by_default(setup: Path, canonical_pair: CanonicalPair) -> None:
    write_manifest(setup / "u" / "m.jsonl", [canonical_pair, canonical_pair])
    loader = ManifestInputLoader(
        ManifestInputCfg.model_validate({"kind": "manifest", "manifest_rel": "u/m.jsonl"})
    )
    items = list(loader)
    assert len(items) == 2
    assert items[0].image_ref == canonical_pair.input
    assert items[0].source_metadata["upstream_use_field"] == "input"
    assert items[0].source_metadata["upstream_pair_id"] == canonical_pair.pair_id


def test_use_field_output(setup: Path, canonical_pair: CanonicalPair) -> None:
    write_manifest(setup / "u" / "m.jsonl", [canonical_pair])
    loader = ManifestInputLoader(
        ManifestInputCfg.model_validate(
            {"kind": "manifest", "manifest_rel": "u/m.jsonl", "use_field": "output"}
        )
    )
    items = list(loader)
    assert items[0].image_ref == canonical_pair.output


def test_limit_caps_pairs(setup: Path, canonical_pair: CanonicalPair) -> None:
    write_manifest(setup / "u" / "m.jsonl", [canonical_pair] * 5)
    loader = ManifestInputLoader(
        ManifestInputCfg.model_validate(
            {"kind": "manifest", "manifest_rel": "u/m.jsonl", "limit": 2}
        )
    )
    assert len(loader) == 2


def test_missing_manifest_raises(setup: Path) -> None:
    with pytest.raises(FileNotFoundError):
        ManifestInputLoader(
            ManifestInputCfg.model_validate(
                {"kind": "manifest", "manifest_rel": "does_not_exist.jsonl"}
            )
        )


def test_propagates_scene_key_when_present(setup: Path, canonical_pair: CanonicalPair) -> None:
    """A source capture's scene_key flows into source_metadata so generated edits
    inherit it and group into the same scene (gconbench.data.scene)."""
    canonical_pair.provenance["scene_key"] = "hypersim/ai_001/cam_00/frame.0000"
    write_manifest(setup / "u" / "m.jsonl", [canonical_pair])
    loader = ManifestInputLoader(
        ManifestInputCfg.model_validate({"kind": "manifest", "manifest_rel": "u/m.jsonl"})
    )
    item = next(iter(loader))
    assert item.source_metadata["scene_key"] == "hypersim/ai_001/cam_00/frame.0000"


def test_omits_scene_key_when_absent(setup: Path, canonical_pair: CanonicalPair) -> None:
    """A pair without a scene_key adds no scene_key key (grouping falls back to
    the input path), so flat-seed runs are unaffected."""
    write_manifest(setup / "u" / "m.jsonl", [canonical_pair])
    loader = ManifestInputLoader(
        ManifestInputCfg.model_validate({"kind": "manifest", "manifest_rel": "u/m.jsonl"})
    )
    item = next(iter(loader))
    assert "scene_key" not in item.source_metadata


def test_propagates_license_and_source(setup: Path, canonical_pair: CanonicalPair) -> None:
    write_manifest(setup / "u" / "m.jsonl", [canonical_pair])
    loader = ManifestInputLoader(
        ManifestInputCfg.model_validate({"kind": "manifest", "manifest_rel": "u/m.jsonl"})
    )
    item = next(iter(loader))
    assert item.license == canonical_pair.license
    assert item.source_id == canonical_pair.source_id
    assert item.source_version == canonical_pair.source_version


def test_refuses_to_seed_from_an_aligned_input(setup: Path, canonical_pair: CanonicalPair) -> None:
    aligned = canonical_pair.model_copy(
        update={"input": canonical_pair.input.model_copy(update={"crop": (5, 0, 1019, 768)})}
    )
    write_manifest(setup / "u" / "m.jsonl", [canonical_pair, aligned])
    with pytest.raises(ValueError, match="aligned input crop"):
        ManifestInputLoader(
            ManifestInputCfg.model_validate({"kind": "manifest", "manifest_rel": "u/m.jsonl"})
        )
    # seeding from the (never cropped) outputs stays allowed
    ManifestInputLoader(
        ManifestInputCfg.model_validate(
            {"kind": "manifest", "manifest_rel": "u/m.jsonl", "use_field": "output"}
        )
    )


def test_refuses_to_seed_from_an_exactly_aligned_output(
    setup: Path, canonical_pair: CanonicalPair
) -> None:
    """The provider would open the whole file while the new row inherited the box."""
    w, h = canonical_pair.output.width, canonical_pair.output.height
    exact = canonical_pair.model_copy(
        update={
            "input": canonical_pair.input.model_copy(
                update={"crop": (0, 1, canonical_pair.input.width, canonical_pair.input.height - 1)}
            ),
            "output": canonical_pair.output.model_copy(
                update={"resample_box": (0.0, 0.25, float(w), h - 0.25)}
            ),
        }
    )
    write_manifest(setup / "u" / "m.jsonl", [canonical_pair, exact])
    with pytest.raises(ValueError, match="resample box"):
        ManifestInputLoader(
            ManifestInputCfg.model_validate(
                {"kind": "manifest", "manifest_rel": "u/m.jsonl", "use_field": "output"}
            )
        )
