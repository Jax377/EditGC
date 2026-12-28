"""The fresh HoliCity test inputs equal the shared split's crops."""

from __future__ import annotations

import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "scripts"))

import build_holicity_fresh_inputs as b  # noqa: E402


def _row(crop_id: str, *, missing: str | None = None) -> dict:
    geometry = {f: {"path": "x"} for f in ("depth_gt", "normals_gt", "camera")}
    if missing:
        geometry[missing] = None
    return {"provenance": {"crop_id": crop_id}, "geometry": geometry}


def test_split_crops_are_200_distinct_panoramas() -> None:
    crops = b.split_crops()
    assert len(crops) == 200
    assert len({c.split("_LD_")[0] for c in crops}) == 200


def test_check_inputs_accepts_exact_match() -> None:
    assert b.check_inputs([_row("a_LD_1"), _row("b_LD_2")], ["a_LD_1", "b_LD_2"]) == []


def test_check_inputs_flags_missing_extra_and_duplicates() -> None:
    problems = b.check_inputs(
        [_row("a_LD_1"), _row("a_LD_1"), _row("c_LD_3")], ["a_LD_1", "b_LD_2"]
    )
    assert len(problems) == 1
    assert "1 extra, 1 missing, 1 duplicated" in problems[0]


def test_check_inputs_flags_missing_gt() -> None:
    for field in ("depth_gt", "normals_gt", "camera"):
        problems = b.check_inputs([_row("a_LD_1", missing=field)], ["a_LD_1"])
        assert problems == [f"1 crop(s) without {field}: ['a_LD_1']"]
