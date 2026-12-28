"""Appendix D.3, synthetic cases only."""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "thesis" / "tools"))
import paired_auroc as paired


def test_ties_and_missing_differences():
    assert paired.auroc([1, np.nan], [0, 1, np.nan]) == pytest.approx(4 / 6)
    with pytest.raises(ValueError, match="Both classes"):
        paired.auroc([], [1])


def test_selects_shared_rows_on_both_sides():
    result = paired.compare(
        np.array([[2, 1], [0, np.nan], [np.nan, 2]]),
        np.array([[1, 2], [4, np.nan], [np.nan, 0]]),
        "w",
    )
    assert result["paired"] == dict(violations=1, controls=1, auroc={"w": 1, "D_prime": 0})
    assert result["primary"]["violations"] == result["primary"]["controls"] == 3


def test_refuses_unverified_inputs(tmp_path):
    p = tmp_path / next(iter(paired.FILES))
    p.parent.mkdir(parents=True)
    p.write_text("changed", encoding="utf-8")
    with pytest.raises(ValueError, match="Unexpected data"):
        paired.run(tmp_path)
