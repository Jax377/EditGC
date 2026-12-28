"""Tests for the folder input loader."""

from __future__ import annotations

from pathlib import Path

import pytest
from PIL import Image

from gconbench.generation.config import FolderInputCfg
from gconbench.generation.loaders.folder import FolderInputLoader


@pytest.fixture
def setup(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    data = tmp_path / "data"
    folder = data / "raw" / "seed"
    folder.mkdir(parents=True)
    for i in range(3):
        Image.new("RGB", (8, 8), (i * 50, 0, 0)).save(folder / f"img_{i:02d}.png")
    monkeypatch.setenv("GCONBENCH_DATA_ROOT", str(data))
    return data


def _cfg(**overrides) -> FolderInputCfg:
    base = {
        "kind": "folder",
        "root_rel": "raw/seed",
        "source_id": "t",
        "source_version": "v1",
        "license": "test",
        "glob": "*.png",
    }
    base.update(overrides)
    return FolderInputCfg.model_validate(base)


def test_yields_three_items_in_sorted_order(setup: Path) -> None:
    loader = FolderInputLoader(_cfg())
    assert len(loader) == 3
    items = list(loader)
    assert len(items) == 3
    paths = [it.image_ref.path for it in items]
    assert paths == sorted(paths)
    assert all(p.startswith("raw/seed/") for p in paths)
    assert all(it.image_ref.height == 8 for it in items)
    assert all(it.image_ref.width == 8 for it in items)
    assert all(it.license == "test" for it in items)


def test_empty_glob_raises(setup: Path) -> None:
    with pytest.raises(FileNotFoundError):
        FolderInputLoader(_cfg(glob="*.tiff"))


def test_missing_root_raises(setup: Path) -> None:
    with pytest.raises(FileNotFoundError):
        FolderInputLoader(_cfg(root_rel="does/not/exist"))


def test_limit_caps_count(setup: Path) -> None:
    loader = FolderInputLoader(_cfg(limit=2))
    assert len(loader) == 2
    assert len(list(loader)) == 2


def test_image_ref_paths_are_relative_posix(setup: Path) -> None:
    loader = FolderInputLoader(_cfg())
    for item in loader:
        assert "\\" not in item.image_ref.path
        assert not Path(item.image_ref.path).is_absolute()
