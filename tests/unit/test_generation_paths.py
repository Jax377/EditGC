"""Output-path scheme and cell-uniqueness tests (audit G1).

The bare ``[^A-Za-z0-9._-] -> "__"`` substitution is many-to-one, so distinct
item ids could share one output file while keeping distinct pair_ids: the
later generation silently overwrote the earlier one and eval scored one pair
against the other pair's image. The path now carries a short hash of the raw
item id, and the runner refuses matrices with output-path or pair_id
collisions up front.
"""

from __future__ import annotations

import re

import pytest

from gconbench.generation.loaders._base import InputItem
from gconbench.generation.paths import output_rel_path
from gconbench.generation.presets import PromptPreset
from gconbench.generation.runner import Cell, _assert_unique_cells
from gconbench.schema import ImageRef

_KW = dict(
    output_subdir="generated",
    provider_id="prov",
    run_id="run",
    preset_name="ps",
    sample_idx=0,
)


def test_output_rel_path_injective_for_colliding_item_ids() -> None:
    ids = ["a/b.png", "a b.png", "a%b.png", "a__b.png"]
    paths = {output_rel_path(item_id=i, **_KW) for i in ids}
    assert len(paths) == len(ids)


def test_output_rel_path_deterministic() -> None:
    assert output_rel_path(item_id="x/y.png", **_KW) == output_rel_path(item_id="x/y.png", **_KW)


def test_output_rel_path_posix_relative_and_sanitized() -> None:
    p = output_rel_path(item_id="raw/seed inputs/x.png", **_KW)
    assert "\\" not in p
    assert not p.startswith("/")
    name = p.rsplit("/", 1)[1]
    assert name.endswith("__s00.png")
    assert re.fullmatch(r"[A-Za-z0-9._-]+", name)


class _StubProvider:
    provider_id = "stub"
    provider_version = "stub/1"


def _cell(item_id: str) -> Cell:
    item = InputItem(
        item_id=item_id,
        image_ref=ImageRef(
            path="raw/x.png",
            sha256="a" * 64,
            height=4,
            width=4,
            channels=3,
            colorspace="sRGB",
        ),
        source_id="src",
        source_version="v1",
        license="test",
    )
    preset = PromptPreset(
        name="ps",
        category="calibration",
        prompt_text="noop",
        intensity="low",
        expected_geometric_change_band="none",
    )
    return Cell(item=item, preset=preset, provider_id="stub", sample_idx=0)


def test_assert_unique_cells_accepts_distinct_items() -> None:
    cells = [_cell("a.png"), _cell("b.png")]
    _assert_unique_cells(cells, {"stub": _StubProvider()}, output_subdir="g", run_id="r")


def test_assert_unique_cells_rejects_duplicate_pair_ids() -> None:
    cells = [_cell("a.png"), _cell("a.png")]
    with pytest.raises(ValueError, match="collision"):
        _assert_unique_cells(cells, {"stub": _StubProvider()}, output_subdir="g", run_id="r")
