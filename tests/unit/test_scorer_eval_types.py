"""The tracer report for the mask recipes, on hand-made score tables.

Spec test point 3: with known orderings, the AUROC per violation type (pastes,
removed, duplicated, moved), per delivered object area and per move distance, scorer
vs median, comes out exactly. The paste headline keeps its key.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))

import scorer_eval_tracer as ev

FILES = {"tripods": "t.csv", "heldout": "h.csv", "head": "head.pt"}


def _row(recipe, violation, relit, scorer, median, area="", delivered=None, distance=""):
    delivered = area if delivered is None else delivered
    return {
        "recipe": recipe,
        "violation": violation,
        "whole_picture": False,
        "area_target": area,
        "area_frac": delivered if violation else "",
        "peak": "",
        "relit": relit,
        "target_area_pct": 100.0 * (2 * delivered if violation == "move" else delivered or 0.0),
        "peak_refpx": "",
        "move_true_refpx": "",
        "distance_refpx": distance,
        "local_area_pct": scorer,
        "median_refpx": median,
        "hole_max": 0.0,
        "whole_picture_move_refpx": 0.0,
    }


def _tables():
    held = [
        _row("identity", "", False, 0.0, 0.10),
        _row("identity", "", False, 0.2, 0.30),
        _row("relight", "", True, 0.1, 0.20),
        _row("relight", "", True, 0.4, 0.50),
    ]
    for relit in (False, True):
        held.append(_row("add_rect", "add", relit, 2.0, 0.0, 0.02))  # median blind
        held.append(_row("remove", "remove", relit, 3.0, 0.25, 0.02))  # median halfway
        # drawn at 20 %, but the nearest object covers 1.1 % of the frame
        held.append(_row("duplicate", "duplicate", relit, 21.0, 0.6, 0.2, delivered=0.011))
        held.append(_row("move", "move", relit, 0.05, 1.0, 0.02, distance=2.0))
        held.append(_row("move", "move", relit, 4.0, 9.0, 0.02, distance=32.0))
    trip = [
        {"local_area_pct": v, "median_refpx": m, "hole_max": 0.0, "probe_median_refpx": m}
        for v, m in ((0.0, 0.1), (0.1, 0.2), (0.3, 0.3), (0.6, 0.4))
    ]
    return held, trip


def test_auroc_per_type_object_area_and_distance():
    held, trip = _tables()
    tab = ev.report(held, trip, FILES)["auroc"]
    assert tab["all pastes vs all twins"]["n_pos"] == 2  # original headline key
    rem = tab["all removed vs all twins"]
    assert rem["local_area_pct"] == 1.0
    assert rem["median_refpx"] == 0.5  # 0.25 beats 2 of the twins' 0.1, 0.3, 0.2, 0.5
    assert rem["n_pos"] == 2 and rem["n_neg"] == 4
    assert tab["removed: plain vs identity"]["n_pos"] == 1
    assert tab["removed: relit vs relight"]["n_neg"] == 2
    # the duplicate is binned on the object it took, beside the drawn area
    assert tab["duplicated, object area 0.02 vs all twins"]["n_pos"] == 2
    assert tab["duplicated, area 0.2 vs all twins"]["n_pos"] == 2
    # a 2 ref-px move the scorer misses (0.05 is above one twin only), a 32 ref-px one
    # it finds; the median finds both
    assert tab["moved, distance 2 ref-px vs all twins"]["local_area_pct"] == 0.25
    assert tab["moved, distance 2 ref-px vs all twins"]["median_refpx"] == 1.0
    assert tab["moved, distance 32 ref-px vs all twins"]["local_area_pct"] == 1.0
    assert tab["all moved vs all twins"]["n_pos"] == 4


def test_matched_hit_rate_and_area_calibration_per_type():
    held, trip = _tables()
    rep = ev.report(held, trip, FILES)
    m = rep["matched_at_scorer_tripod_fa"]
    # scorer: tripod FA at 0.5 % is 1 of 4, so its matched cut is 0.6
    assert m["local_area_pct"]["hit_rate"]["moved"] == 0.5
    assert m["local_area_pct"]["hit_rate"]["removed"] == 1.0
    # median: at FA 0.25 on the tripods' 0.1, 0.2, 0.3, 0.4 the cut is 0.4
    assert m["median_refpx"]["hit_rate"]["removed"] == 0.0
    assert m["median_refpx"]["hit_rate"]["moved"] == 1.0
    cal = rep["area_ratio_median"]
    assert cal["removed, area 0.02"] == pytest.approx(3.0 / 2.0)
    # a move violates the old and the new place: 4 % of the frame
    assert cal["moved, area 0.02"] == pytest.approx((0.05 / 4.0 + 4.0 / 4.0) / 2.0, abs=1e-4)


def test_size_bin_is_the_nearest_held_out_area_in_log():
    assert ev.size_bin(0.011, (0.005, 0.02, 0.05)) == 0.02
    assert ev.size_bin(0.009, (0.005, 0.02, 0.05)) == 0.005
