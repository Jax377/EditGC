"""The tracer evaluation's report per violation type and size bin.

Hand-made score rows whose orderings are known: AUROC per type and area bin for the
scorer and the median, the whole-picture section, and the held-out plan that feeds it.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))

import scorer_eval_tracer as ev


def _row(recipe, violation="", area="", peak="", relit=False, scorer=0.0, median=0.0, **kw):
    r = {
        "recipe": recipe,
        "violation": violation,
        "whole_picture": False,
        "area_target": area,
        "peak": peak,
        "relit": relit,
        "target_area_pct": kw.pop("target_area_pct", 0.0),
        "peak_refpx": kw.pop("peak_refpx", peak),
        "move_true_refpx": "",
        "local_area_pct": scorer,
        "median_refpx": median,
        "hole_max": 0.0,
        "whole_picture_move_refpx": 0.0,
    }
    r.update(kw)
    return r


def _tripods(n=10):
    return [
        {"local_area_pct": 0.0, "median_refpx": 0.1, "hole_max": 0.0, "probe_median_refpx": 0.1}
        for _ in range(n)
    ]


FILES = {"tripods": "t.csv", "heldout": "h.csv", "head": "head.pt"}


def test_auroc_per_type_and_size_bin_scorer_vs_median():
    twins = [_row("identity", scorer=0.0, median=0.2), _row("relight", relit=True, median=0.3)]
    held = list(twins)
    # stretch: the scorer separates both bins, the median only the large one
    held += [
        _row(
            "stretch",
            "stretch",
            0.02,
            4.0,
            scorer=1.0,
            median=0.1,
            target_area_pct=2.0,
            peak_refpx=1.5,
        )
    ]
    held += [_row("stretch", "stretch", 0.2, 4.0, scorer=10.0, median=0.5, target_area_pct=20.0)]
    # bend: the scorer misses the small bin (ties the twins at 0), the median ranks it in between
    held += [_row("bend", "bend", 0.02, 16.0, scorer=0.0, median=0.25, target_area_pct=1.0)]
    held += [
        _row("bend", "bend", 0.2, 16.0, relit=True, scorer=5.0, median=1.0, target_area_pct=10.0)
    ]
    rep = ev.report(held, _tripods(), FILES)
    t = rep["auroc"]
    assert t["stretch, support 0.02 vs all twins"]["local_area_pct"] == 1.0
    assert t["stretch, support 0.02 vs all twins"]["median_refpx"] == 0.0
    assert t["stretch, support 0.2 vs all twins"]["median_refpx"] == 1.0
    assert t["bend, support 0.02 vs all twins"]["local_area_pct"] == 0.5  # ties count half
    assert t["bend, support 0.02 vs all twins"]["median_refpx"] == 0.5
    assert t["bend, nominal push 16 ref-px vs all twins"]["n_pos"] == 2
    assert t["all stretch vs all twins"]["n_neg"] == 2
    assert t["bend: relit vs relight"]["n_pos"] == 1 and t["bend: relit vs relight"]["n_neg"] == 1
    assert t["all local violations vs all twins"]["n_pos"] == 4
    # measured bins: the clipped stretch push (nominal 4, delivered 1.5 ref-px) and the
    # violated areas 2 % and 20 %
    assert t["stretch, delivered push 0-2 ref-px vs all twins"]["n_pos"] == 1
    assert t["stretch, delivered push 2-8 ref-px vs all twins"]["n_pos"] == 1
    assert t["stretch, violated 1-3.2 % vs all twins"]["local_area_pct"] == 1.0
    assert t["stretch, violated 14.1-100 % vs all twins"]["median_refpx"] == 1.0
    assert "pastes, violated" not in " ".join(t)
    assert rep["area_ratio_median"]["stretch, area 0.2"] == pytest.approx(0.5)
    assert rep["area_ratio_median"]["bend, area 0.02"] == 0.0
    hits = rep["matched_at_scorer_tripod_fa"]["local_area_pct"]["hit_rate"]
    assert hits == {"stretch": 1.0, "bend": 0.5}


def test_pastes_keep_the_tracer_headline():
    held = [_row("identity"), _row("relight", relit=True)]
    held += [_row("add_rect", "add", 0.05, scorer=3.0, median=0.0, target_area_pct=5.0)]
    held += [_row("add_seamless", "add", 0.05, relit=True, scorer=3.0, target_area_pct=5.0)]
    rep = ev.report(held, _tripods(), FILES)
    assert rep["auroc"]["all pastes vs all twins"]["local_area_pct"] == 1.0
    assert "add_rect vs all twins" in rep["auroc"]
    assert "all local violations vs all twins" not in rep["auroc"]  # one type only
    assert rep["whole_picture"] == {}
    assert "all pastes vs all twins" in ev._text(rep)


def test_whole_picture_section_reads_move_against_the_transform():
    held = [_row("identity"), _row("relight", relit=True)]
    for got, area in ((15.0, 0.0), (17.0, 1.0)):
        held.append(
            _row(
                "wp_shift",
                whole_picture=True,
                move_true_refpx=16.0,
                whole_picture_move_refpx=got,
                median_refpx=16.0,
                scorer=area,
            )
        )
    rep = ev.report(held, _tripods(), FILES)
    w = rep["whole_picture"]["wp_shift"]
    assert w["n"] == 2
    assert w["move_ratio_p50"] == pytest.approx(1.0)
    assert w["move_abs_err_refpx_p50"] == pytest.approx(1.0)
    assert w["local_area_rate_ge_cut"] == 0.5
    assert rep["whole_picture"]["all"]["n"] == 2
    assert "Whole-picture moves" in ev._text(rep)


def test_displacement_heldout_plan_pairs_every_frame_with_its_twins():
    from gconbench.scorer.plans import (
        HELDOUT_AREAS,
        HELDOUT_PEAKS,
        HELDOUT_WHOLE_PICTURE,
        heldout_displacement_plan,
        heldout_plan,
    )

    class Src:
        def items(self):
            return [f"s{i}/{j}" for i in range(3) for j in range(8)]

        def scene_of(self, item):
            return item.split("/")[0]

    plan = heldout_displacement_plan(Src(), frames_per_scene=2)
    paste = heldout_plan(Src(), frames_per_scene=2)
    twins = [e for e in plan if e["recipe"] in ("relight", "identity")]
    assert twins == [e for e in paste if e["recipe"] in ("relight", "identity")]  # same frames
    per_frame = 2 + 2 * len(HELDOUT_AREAS) * len(HELDOUT_PEAKS) * 2 + len(HELDOUT_WHOLE_PICTURE) * 2
    assert len(plan) == 6 * per_frame
    rs = {e["item"]: e["params"]["relight_seed"] for e in plan if e["recipe"] == "relight"}
    for e in plan:
        if e["params"].get("relit"):
            assert e["params"]["relight_seed"] == rs[e["item"]]
