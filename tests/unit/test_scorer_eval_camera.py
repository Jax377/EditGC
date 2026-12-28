"""The ScanNet++ DEV real-photo check on hand-made maps and rows.

Spec test point 3: with known orderings the per-pixel AUROC, the hit and false-alarm
rates of binary channels, the three truths and the paired scorer - hole differences
come out exactly.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))

import scorer_eval_camera as ev
from gconbench.scorer.builder.camera import MIXED, OCCLUDED, OUT_OF_FRAME, UNKNOWN_A, VISIBLE
from gconbench.scorer.builder.targets import IGNORE


def test_pixel_auroc_orders_ties_and_minimum_class() -> None:
    lab = np.array([1, 1, 0, 0, 0], dtype=bool)
    assert ev.pixel_auroc(np.array([5, 4, 3, 2, 1]), lab, min_class=1) == 1.0
    assert ev.pixel_auroc(np.array([1, 2, 3, 4, 5]), lab, min_class=1) == 0.0
    # one positive above every negative, one tied with one of them: (3 + 2.5) / 6
    assert ev.pixel_auroc(np.array([9, 3, 3, 2, 1]), lab, min_class=1) == pytest.approx(5.5 / 6)
    # a binary channel: AUROC = (1 + hit - false alarm) / 2 = (1 + 1/2 - 1/3) / 2
    flag = np.array([1, 0, 1, 0, 0], dtype=float)
    assert ev.pixel_auroc(flag, lab, min_class=1) == pytest.approx((1 + 0.5 - 1 / 3) / 2)
    assert np.isnan(ev.pixel_auroc(np.arange(5), lab, min_class=3))


def test_truth_masks_split_holes_parallax_and_the_band() -> None:
    old = np.array([[2, 3, 1, 1, 0, 1]])  # oof, occ, visible, visible, unknown, visible
    new = np.array([[OUT_OF_FRAME, OCCLUDED, VISIBLE, VISIBLE, UNKNOWN_A, VISIBLE]])
    tgt = np.array([[IGNORE, 1, 1, IGNORE, IGNORE, 0]], dtype=np.uint8)
    res = np.array([[np.nan, np.nan, 3.0, 0.1, np.nan, 0.0]])
    m = ev.truth_masks(old, new, tgt, res)
    pos, neg = m["nocp_prereg"]
    assert pos.tolist() == [[True, True, False, False, False, False]]
    assert neg.tolist() == [[False, False, True, True, False, True]]
    # the out-of-frame cell the whole-picture move explains (no loss) is in no class
    pos, neg = m["holes"]
    assert pos.tolist() == [[False, True, False, False, False, False]]
    assert neg.tolist() == [[False, False, False, True, False, True]]
    pos, neg = m["target"]
    assert pos.tolist() == [[False, True, True, False, False, False]]
    assert neg.tolist() == [[False, False, False, True, False, True]]
    assert MIXED not in new


def test_pair_rows_report_auroc_hit_and_false_alarm() -> None:
    pos = np.array([True, True, False, False])
    neg = ~pos
    chans = {
        "s": (np.array([0.9, 0.2, 0.1, 0.3]), False),
        "b": (np.array([1.0, 0.0, 1.0, 0.0]), True),
    }
    rows = ev.pair_rows({"pair_id": "p"}, chans, {"target": (pos, neg)}, min_class=1)
    by = {r["channel"]: r for r in rows}
    assert by["s"]["auroc"] == pytest.approx(0.75)
    assert np.isnan(by["s"]["hit"])
    assert (by["b"]["hit"], by["b"]["fa"]) == (0.5, 0.5)
    assert by["b"]["auroc"] == pytest.approx(0.5)
    assert (by["b"]["n_pos"], by["b"]["n_neg"]) == (2, 2)


def _rows(pid: str, scene: str, rung: float, scorer: float, hole: float) -> list[dict]:
    base = {"pair_id": pid, "scene": scene, "rung": rung, "dir": "ab", "truth": "holes"}
    return [
        {**base, "channel": "scorer:h", "auroc": scorer, "hit": np.nan, "fa": np.nan},
        {**base, "channel": "hole@0.5", "auroc": hole, "hit": 0.5, "fa": 0.1},
    ]


def test_summarize_pairs_scorer_with_hole_per_pair_and_rung() -> None:
    rows = (
        _rows("p1", "s1", 20, 0.9, 0.8)
        + _rows("p2", "s1", 40, 0.7, 0.8)
        + _rows("p3", "s2", 40, 0.95, 0.6)
        + _rows("p0", "s2", 0, 0.1, 0.9)  # an anchor row is never a moving pair
    )
    rep = ev.summarize(rows, ["h"])
    o = rep["overall"]["holes|ab|scorer:h"]
    assert o["auroc_median"] == pytest.approx(0.9) and o["n"] == 3
    assert rep["overall"]["holes|ab|hole@0.5"]["fa_median"] == pytest.approx(0.1)
    p = rep["paired"]["holes|ab|scorer:h-hole@0.5"]
    assert p["median_diff"] == pytest.approx(0.1) and p["n"] == 3
    assert p["share_scorer_higher"] == pytest.approx(2 / 3)
    assert p["per_rung"] == {"20": pytest.approx(0.1), "40": pytest.approx(0.125)}
    lo, hi = p["ci95"]
    assert lo <= p["median_diff"] <= hi
    assert rep["per_rung"]["holes|ab|scorer:h|40"] == pytest.approx(0.825)


def test_scene_bootstrap_of_one_scene_is_its_median() -> None:
    med, (lo, hi) = ev.scene_bootstrap_median([0.1, 0.2, 0.3], ["s", "s", "s"], b=50)
    assert med == lo == hi == pytest.approx(0.2)


def test_cache_measured_band_is_read_from_its_plan(tmp_path) -> None:
    """The evaluation rebuilds each pair's truth with the band rule its cache
    was built with; a cache from before the switch was built with no_loss."""
    import json

    (tmp_path / "old").mkdir()
    (tmp_path / "old" / "plan.json").write_text(json.dumps({"args": {"plan": "dev_camera"}}))
    (tmp_path / "new").mkdir()
    (tmp_path / "new" / "plan.json").write_text(
        json.dumps({"args": {"plan": "dev_camera", "measured_band": "preserved"}})
    )
    assert ev.cache_measured_band(tmp_path / "old") == "no_loss"
    assert ev.cache_measured_band(tmp_path / "new") == "preserved"
