"""The scorer's own floors on hand-made score tables.

Every number is known by construction: a tripod table with a fixed count of pairs at or
above the false-alarm cut, a calibration table whose reported area is an exact line of
the true area, and a cluster bootstrap whose interval must widen when pairs of one
cluster move together.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
import pytest

from gconbench.scorer import floors as fl


def _tripods(areas, w, scenes=None):
    scenes = scenes or [f"s{i % 4}" for i in range(len(areas))]
    return [
        {"pair_id": f"p{i}", "scene": s, "local_area_pct": a, "whole_picture_move_refpx": m}
        for i, (a, m, s) in enumerate(zip(areas, w, scenes, strict=True))
    ]


def _held(true, reported, violation="move", scenes=None):
    scenes = scenes or [f"s{i % 5}" for i in range(len(true))]
    return [
        {
            "stem": f"x{i}",
            "scene": s,
            "violation": violation,
            "target_area_pct": t,
            "local_area_pct": r,
        }
        for i, (t, r, s) in enumerate(zip(true, reported, scenes, strict=True))
    ]


# tripod floor


def test_false_alarm_rate_counts_pairs_at_or_above_the_cut():
    rows = _tripods([0.0, 0.49, 0.5, 3.0, 0.0, 0.0, 0.0, 0.0], [0.1] * 8)
    got = fl.tripod_floor(rows)
    assert got["n"] == 8
    assert got["fa_k"] == 2  # 0.5 counts (at or above), 0.49 does not
    assert got["fa_rate"] == pytest.approx(0.25)
    assert got["area_max"] == pytest.approx(3.0)


def test_w_floor_is_the_distribution_of_the_whole_picture_move():
    rows = _tripods([0.0] * 5, [0.1, 0.2, 0.3, 0.4, 0.5])
    got = fl.tripod_floor(rows)
    assert (got["w_n"], got["w_no_value"]) == (5, 0)
    assert got["w_p50"] == got["w_p50_valued"] == pytest.approx(0.3)
    assert got["w_p95"] == got["w_p95_valued"] == pytest.approx(0.48)
    assert got["w_max"] == got["w_max_valued"] == pytest.approx(0.5)


# Pairs without w: the floor runs over ALL pairs, a pair
# without w counts as larger than every value, a percentile that falls on such a pair has
# no value, a maximum has none as soon as one pair has none. The count stands beside it and
# the number over the pairs with a value is kept as a diagnostic.


def test_one_pair_without_w_stays_in_the_floor_and_leaves_the_maximum_without_a_value():
    rows = _tripods([0.0] * 5, [0.1, 0.2, 0.3, 0.4, float("nan")])
    got = fl.tripod_floor(rows)
    assert (got["n"], got["w_n"], got["w_no_value"]) == (5, 5, 1)
    assert got["w_p50"] == pytest.approx(0.3)  # the third of five; the drop gave 0.25
    assert np.isnan(got["w_p95"])  # between 0.4 and the pair without w
    assert np.isnan(got["w_max"])
    assert got["w_p50_valued"] == pytest.approx(0.25)
    assert got["w_p95_valued"] == pytest.approx(0.385)
    assert got["w_max_valued"] == pytest.approx(0.4)
    # the local area is never missing: its numbers do not see the missing w
    assert got["fa_rate"] == 0.0 and got["area_max"] == 0.0


def test_an_empty_cell_is_a_pair_without_w():
    rows = _tripods([0.0] * 3, [0.1, "", 0.3])  # the tables write '' for a missing number
    got = fl.tripod_floor(rows)
    assert (got["w_n"], got["w_no_value"]) == (3, 1)
    assert got["w_p50"] == pytest.approx(0.3) and np.isnan(got["w_max"])


def test_many_pairs_without_w_leave_the_median_without_a_value():
    nan = float("nan")
    got = fl.tripod_floor(_tripods([0.0] * 5, [0.1, 0.2, nan, nan, nan]))
    assert (got["w_n"], got["w_no_value"]) == (5, 3)
    assert np.isnan(got["w_p50"]) and np.isnan(got["w_p95"]) and np.isnan(got["w_max"])
    assert got["w_p50_valued"] == pytest.approx(0.15)
    assert got["w_max_valued"] == pytest.approx(0.2)
    got = fl.tripod_floor(_tripods([0.0] * 2, [nan, nan]))  # no pair has a w
    assert (got["w_n"], got["w_no_value"]) == (2, 2)
    assert all(np.isnan(got[k]) for k in ("w_p50", "w_max", "w_p50_valued", "w_max_valued"))


def test_a_percentile_exactly_on_a_pair_with_w_keeps_its_value():
    """The convention of the editor tables (percentile_ext): linear between two neighbours;
    between a value and a pair without one there is no value; exactly on a pair, that pair."""
    w = [0.01 * i for i in range(20)]
    # 21 pairs: the 95th percentile is the 20th of them exactly, the largest with a w
    got = fl.tripod_floor(_tripods([0.0] * 21, [*w, float("nan")]))
    assert got["w_p95"] == pytest.approx(0.19) and np.isnan(got["w_max"])
    # 20 pairs: it lies between the 19th and the 20th, the pair without w
    got = fl.tripod_floor(_tripods([0.0] * 20, [*w[:19], float("nan")]))
    assert np.isnan(got["w_p95"]) and got["w_p50"] == pytest.approx(0.095)


# A missing local area is not a pair without a value: the area is never missing (the rule
# above rests on that), so a table with one is a broken input and the reader stops.


@pytest.mark.parametrize("bad", [float("nan"), "", float("inf")])
def test_a_fixed_camera_pair_without_a_local_area_is_an_error(bad):
    rows = _tripods([0.0, bad, 0.2, bad], [0.1] * 4)
    with pytest.raises(ValueError, match=r"everett.*2 of 4 .*local area"):
        fl.tripod_floor(rows, population="everett")
    with pytest.raises(ValueError, match="2 of 4"):  # also without a name
        fl.tripod_floor(rows)


def test_a_positive_without_a_reported_area_is_an_error_of_the_calibration():
    rows = _held([1.0, 2.0, 4.0, 8.0], [1.0, float("nan"), 4.0, ""])
    with pytest.raises(ValueError, match=r"hypersim_dev.*2 of 4 .*local area"):
        fl.calibration(rows, population="hypersim_dev")
    # the table is broken whichever type is asked for
    rows = _held([1.0, 2.0, 4.0], [1.0, 2.0, 4.0], violation="move")
    rows += _held([1.0], [float("nan")], violation="add")
    with pytest.raises(ValueError, match="1 of 4"):
        fl.calibration(rows, violation="move")


def test_a_missing_or_empty_target_area_stays_filtered():
    # only the REPORTED area must be there: a positive with no target or a target of 0 has
    # no true area to compare with and is left out, as before; a twin is not read at all
    rows = _held([1.0, 2.0, 4.0], [1.0, 2.0, 4.0])
    rows += _held(["", float("nan"), 0.0, -1.0], [5.0, 6.0, 7.0, 8.0])
    rows += _held([""], [float("nan")], violation="")  # a twin: no violation
    got = fl.calibration(rows)
    assert got["n"] == 3 and got["slope"] == pytest.approx(1.0)


def test_table_stops_on_a_missing_local_area_and_names_the_population(tmp_path):
    trip = _tripods([0.0, "", 0.0, 0.0], [0.1] * 4)
    head = _one_head(tmp_path, trip)
    with pytest.raises(ValueError, match=r"dev_tripods.*tripod_scores\.csv.*1 of 4 "):
        fl.floor_table([head], b=5)
    _write(head / "eval_multilum" / "tripod_scores.csv", _tripods([0.0] * 4, [0.1] * 4))
    held = _held([0.5, 2.0, 5.0], [0.5, "", 5.0])
    _write(head / "eval_multilum" / "heldout_scores.csv", held)
    with pytest.raises(ValueError, match=r"multilum_dev.*heldout_scores\.csv.*1 of 3 "):
        fl.floor_table([head], b=5)


def _by(table, pop="dev_tripods"):
    return {r["stat"]: r for r in table if r["population"] == pop and r["subset"] == "all"}


def _one_head(tmp_path, trip):
    true = [0.5, 2.0, 5.0, 10.0, 20.0] * 4
    held = _held(true, true)
    _write(tmp_path / "h" / "eval" / "heldout_scores.csv", held)
    _write(tmp_path / "h" / "eval_multilum" / "heldout_scores.csv", held)
    _write(tmp_path / "h" / "eval_multilum" / "tripod_scores.csv", trip)
    return tmp_path / "h"


def _end(draws, q):
    """An interval end by hand: linear between two neighbouring draws, no value when a
    neighbour that is used lies beyond every value (inf)."""
    x = np.sort(np.asarray(draws, dtype=float))
    pos = q * (len(x) - 1)
    i = int(np.floor(pos))
    used = x[i : i + 1] if pos == i else x[i : i + 2]
    if np.isinf(used).any():
        return float("nan")
    return float(used[0] if len(used) == 1 else used[0] + (pos - i) * (used[1] - used[0]))


def test_table_with_one_pair_without_w_counts_it_inside_every_draw(tmp_path):
    scenes = [f"s{i % 4}" for i in range(40)]
    w = [0.01 * (i + 1) for i in range(40)]
    w[3] = ""  # scene s3 holds the pair without w
    head = _one_head(tmp_path, _tripods([0.0] * 40, w, scenes))
    by = _by(fl.floor_table([head], b=200))
    assert list(fl.FIELDS[-2:]) == ["n_no_value", "value_valued"]
    for stat in fl.TRIPOD_STATS:
        r = by[stat]
        assert r["n"] == 40
        assert r["n_no_value"] == (1 if stat.startswith("w_") else 0), stat
    # the maximum has no value; the largest w that exists stands in the diagnostic
    assert np.isnan(by["w_max"]["value"]) and by["w_max"]["value_valued"] == pytest.approx(0.4)
    # the median of 40 lies between the 20th and 21st of all pairs: 0.21 and 0.22 (the
    # pair without w is the largest); over the 39 with a value it is the 20th: 0.21
    assert by["w_p50"]["value"] == pytest.approx(0.215)
    assert by["w_p50"]["value_valued"] == pytest.approx(0.21)
    # area rows: nothing is missing, the diagnostic repeats the value
    assert by["fa_rate"]["value_valued"] == by["fa_rate"]["value"] == 0.0
    # the interval, by hand with the same draws: a draw that holds scene s3 has no maximum
    rng = np.random.default_rng(fl.SEED)
    val = np.array([float(x) if x != "" else np.inf for x in w])
    groups = [np.array([i for i in range(40) if scenes[i] == f"s{k}"]) for k in range(4)]
    mx, med = [], []
    for _ in range(200):
        idx = np.concatenate([groups[k] for k in rng.integers(0, 4, size=4)])
        mx.append(val[idx].max())
        med.append(_end(val[idx], 0.5))  # nan when the draw's median has no value
    assert 0 < np.isinf(mx).mean() < 0.975  # some draws have a maximum, most have none
    assert by["w_max"]["lo"] == pytest.approx(_end(mx, 0.025))
    assert np.isfinite(by["w_max"]["lo"]) and np.isnan(by["w_max"]["hi"])
    # every draw's median has a value here (at most 4 of 40 pairs without w in a draw)
    assert not np.isnan(med).any()
    assert by["w_p50"]["lo"] == pytest.approx(_end(med, 0.025))
    assert by["w_p50"]["hi"] == pytest.approx(_end(med, 0.975))


def test_table_with_many_pairs_without_w_has_no_value_and_no_interval(tmp_path):
    scenes = [f"s{i % 4}" for i in range(40)]
    w = [0.01 * (i + 1) if i % 4 == 0 else "" for i in range(40)]  # only scene s0 has w
    head = _one_head(tmp_path, _tripods([0.0] * 40, w, scenes))
    table = fl.floor_table([head], b=100)
    by = _by(table)
    for stat in ("w_p50", "w_p95", "w_max"):
        r = by[stat]
        assert np.isnan(r["value"]) and (r["n"], r["n_no_value"]) == (40, 30), stat
        assert np.isfinite(r["value_valued"]), stat
    # a draw has a median only when it holds scene s0 at least three times of four
    assert np.isnan(by["w_p50"]["hi"]) and np.isnan(by["w_max"]["lo"])
    # the text table and the csv carry "nan" and the count, never a 0 for the value
    line = next(ln for ln in fl.text_table(table).splitlines() if " w_max " in ln)
    assert line.split()[-2:] == ["30", f"{0.37:.4f}"] and " nan " in line


def test_mean_over_heads_has_no_value_when_one_head_has_none(tmp_path):
    w_full = [0.2] * 16
    w_hole = [0.2] * 15 + [""]
    for name, w in (("h0", w_full), ("h1", w_hole)):
        true = [0.5, 2.0, 5.0, 10.0, 20.0] * 4
        _write(tmp_path / name / "eval" / "heldout_scores.csv", _held(true, true))
        _write(tmp_path / name / "eval_multilum" / "heldout_scores.csv", _held(true, true))
        _write(tmp_path / name / "eval_multilum" / "tripod_scores.csv", _tripods([0.0] * 16, w))
    rows = fl.floor_table([tmp_path / "h0", tmp_path / "h1"], b=20)
    by = {(r["head"], r["stat"]): r for r in rows if r["population"] == "dev_tripods"}
    assert by[("h0", "w_max")]["value"] == pytest.approx(0.2)
    assert np.isnan(by[("h1", "w_max")]["value"])
    mean = by[("mean of 2 heads", "w_max")]
    assert np.isnan(mean["value"]) and mean["value_valued"] == pytest.approx(0.2)
    assert mean["n_no_value"] == 1  # the largest count among the heads
    mean = by[("mean of 2 heads", "w_p50")]  # the median does not fall on the one pair
    assert mean["value"] == pytest.approx(0.2) and mean["n_no_value"] == 1
    assert by[("mean of 2 heads", "fa_rate")]["n_no_value"] == 0


def test_calibration_rows_carry_a_zero_count(tmp_path):
    _head(tmp_path, "h0", 0.9, 2)
    rows = fl.floor_table([tmp_path / "h0"], b=20)
    cal = [r for r in rows if r["stat"] in fl.CALIBRATION_STATS]
    assert cal and all(r["n_no_value"] == 0 for r in cal)
    assert all(r["value_valued"] == pytest.approx(r["value"], nan_ok=True) for r in cal)


def test_another_cut_changes_only_the_rate():
    rows = _tripods([0.0, 1.0, 2.0, 3.0], [0.1] * 4)
    assert fl.tripod_floor(rows, cut=2.0)["fa_rate"] == pytest.approx(0.5)
    assert fl.tripod_floor(rows, cut=2.0)["area_p50"] == fl.tripod_floor(rows)["area_p50"]


# calibration


def test_slope_and_intercept_of_an_exact_line():
    true = np.array([0.5, 2.0, 5.0, 10.0, 20.0] * 4)
    got = fl.calibration(_held(true, 0.8 * true + 0.3))
    assert got["n"] == 20
    assert got["slope"] == pytest.approx(0.8)
    assert got["intercept"] == pytest.approx(0.3)


def test_a_perfect_head_has_slope_one_and_ratio_one():
    true = np.array([0.5, 2.0, 5.0, 10.0, 20.0])
    got = fl.calibration(_held(true, true))
    assert got["slope"] == pytest.approx(1.0)
    assert got["intercept"] == pytest.approx(0.0, abs=1e-12)
    assert got["ratio_p50"] == pytest.approx(1.0)


def test_calibration_reads_only_positives_with_a_true_area():
    rows = _held([1.0, 2.0, 4.0], [1.0, 2.0, 4.0])
    rows += _held([0.0, 0.0], [50.0, 60.0], violation="")  # twins: no violation, no true area
    rows += _held([0.0], [70.0])  # a positive whose target is empty has no true area to compare
    got = fl.calibration(rows)
    assert got["n"] == 3
    assert got["slope"] == pytest.approx(1.0)


def test_calibration_of_one_type():
    rows = _held([1.0, 2.0, 4.0], [2.0, 4.0, 8.0], violation="move")
    rows += _held([1.0, 2.0, 4.0], [1.0, 2.0, 4.0], violation="add")
    assert fl.calibration(rows, violation="move")["slope"] == pytest.approx(2.0)
    assert fl.calibration(rows, violation="add")["slope"] == pytest.approx(1.0)


def test_too_few_points_or_one_true_area_give_no_slope():
    assert np.isnan(fl.calibration(_held([1.0], [1.0]))["slope"])
    assert np.isnan(fl.calibration(_held([2.0, 2.0, 2.0], [1.0, 2.0, 3.0]))["slope"])


# bootstrap


def test_interval_contains_the_estimate_and_is_reproducible():
    rng = np.random.default_rng(1)
    areas = np.where(rng.random(200) < 0.1, 1.0, 0.0)
    rows = _tripods(areas, [0.1] * 200, scenes=[f"s{i % 8}" for i in range(200)])
    stat = lambda r: fl.tripod_floor(r)["fa_rate"]  # noqa: E731
    lo, hi = fl.cluster_interval(rows, stat, b=500, seed=0)
    assert lo <= stat(rows) <= hi
    assert (lo, hi) == fl.cluster_interval(rows, stat, b=500, seed=0)


def test_interval_is_wider_when_the_false_alarms_sit_in_one_cluster():
    scenes = [f"s{i // 25}" for i in range(200)]  # 8 clusters of 25
    spread = [1.0 if i % 25 == 0 else 0.0 for i in range(200)]  # one per cluster
    lumped = [1.0 if i < 8 else 0.0 for i in range(200)]  # all eight in cluster s0
    stat = lambda r: fl.tripod_floor(r)["fa_rate"]  # noqa: E731
    lo_s, hi_s = fl.cluster_interval(_tripods(spread, [0.1] * 200, scenes), stat, b=500, seed=0)
    lo_l, hi_l = fl.cluster_interval(_tripods(lumped, [0.1] * 200, scenes), stat, b=500, seed=0)
    assert hi_s - lo_s == pytest.approx(0.0)  # every cluster carries the same rate
    assert hi_l - lo_l > 0.02


def test_cluster_map_replaces_the_scene_as_the_resampled_unit():
    rows = _tripods([1.0, 0.0, 0.0, 0.0], [0.1] * 4, scenes=["a1", "a2", "b1", "b2"])
    groups = fl.cluster_rows(rows, {"a1": "a", "a2": "a", "b1": "b", "b2": "b"})
    assert sorted(len(g) for g in groups) == [2, 2]
    with pytest.raises(ValueError, match="b2"):
        fl.cluster_rows(rows, {"a1": "a", "a2": "a", "b1": "b"})  # a scene without a cluster


# driver


def _write(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def _head(root: Path, name: str, slope: float, n_fa: int) -> None:
    true = [0.5, 2.0, 5.0, 10.0, 20.0] * 6
    held = _held(true, [slope * t for t in true]) + _held([0.0] * 4, [0.0] * 4, violation="")
    for r in held:  # the file writes an empty string where a number is missing
        r["target_area_pct"] = r["target_area_pct"] if r["violation"] else ""
    trip = _tripods([1.0] * n_fa + [0.0] * (16 - n_fa), [0.2] * 16)
    _write(root / name / "eval" / "heldout_scores.csv", held)
    _write(root / name / "eval_multilum" / "heldout_scores.csv", held)
    _write(root / name / "eval_multilum" / "tripod_scores.csv", trip)


def test_table_has_one_row_per_head_and_number_and_names_its_file(tmp_path):
    _head(tmp_path, "h0", 0.9, 2)
    _head(tmp_path, "h1", 1.1, 4)
    rows = fl.floor_table([tmp_path / "h0", tmp_path / "h1"], b=50)
    by = {(r["head"], r["population"], r["stat"]): r for r in rows}
    assert by[("h0", "dev_tripods", "fa_rate")]["value"] == pytest.approx(2 / 16)
    assert by[("h1", "dev_tripods", "fa_rate")]["value"] == pytest.approx(4 / 16)
    assert by[("h0", "hypersim_dev", "slope")]["value"] == pytest.approx(0.9)
    assert by[("h1", "multilum_dev", "slope")]["value"] == pytest.approx(1.1)
    assert by[("h0", "dev_tripods", "w_p95")]["value"] == pytest.approx(0.2)
    assert by[("h0", "dev_tripods", "fa_rate")]["source"].endswith("tripod_scores.csv")
    assert by[("h0", "dev_tripods", "fa_rate")]["n"] == 16
    mean = by[("mean of 2 heads", "dev_tripods", "fa_rate")]
    assert mean["value"] == pytest.approx(3 / 16)
    assert mean["lo"] is None  # a mean over heads has no interval of its own


def test_table_intervals_equal_the_row_bootstrap(tmp_path):
    """The table reads each draw once for all its numbers, on arrays; the interval must be
    the one cluster_interval gives for the same number, draws and clusters."""
    rng = np.random.default_rng(3)
    true = rng.choice([0.5, 2.0, 5.0, 10.0, 20.0], size=120)
    reported = true * 0.7 + rng.normal(0, 0.5, 120)
    held = _held(true, reported, scenes=[f"s{i % 6}" for i in range(120)])
    held += _held([0.0] * 6, [0.0] * 6, violation="", scenes=[f"s{i}" for i in range(6)])
    for r in held:
        r["target_area_pct"] = r["target_area_pct"] if r["violation"] else ""
    areas = np.where(rng.random(48) < 0.2, 1.0, 0.0)
    trip = _tripods(areas, rng.random(48), scenes=[f"t{i % 8}" for i in range(48)])
    for sub, rows in [
        ("eval/heldout_scores.csv", held),
        ("eval_multilum/heldout_scores.csv", held),
        ("eval_multilum/tripod_scores.csv", trip),
    ]:
        _write(tmp_path / "h" / sub, rows)
    table = fl.floor_table([tmp_path / "h"], b=200)
    by = {(r["population"], r["subset"], r["stat"]): r for r in table}
    held_read = fl.read_rows(tmp_path / "h" / "eval" / "heldout_scores.csv")
    trip_read = fl.read_rows(tmp_path / "h" / "eval_multilum" / "tripod_scores.csv")
    slope = by[("hypersim_dev", "all local violations", "slope")]
    assert (slope["lo"], slope["hi"]) == fl.cluster_interval(
        held_read, lambda r: fl.calibration(r)["slope"], b=200
    )
    assert slope["lo"] < slope["value"] < slope["hi"]
    fa = by[("dev_tripods", "all", "fa_rate")]
    assert (fa["lo"], fa["hi"]) == fl.cluster_interval(
        trip_read, lambda r: fl.tripod_floor(r)["fa_rate"], b=200
    )
    w95 = by[("dev_tripods", "all", "w_p95")]
    assert (w95["lo"], w95["hi"]) == fl.cluster_interval(
        trip_read, lambda r: fl.tripod_floor(r)["w_p95"], b=200
    )


def test_extra_tripod_set_with_its_cluster_file(tmp_path):
    _head(tmp_path, "h0", 1.0, 2)
    trip = _tripods([1.0, 0.0, 0.0, 0.0], [0.3] * 4, scenes=["a1", "a2", "b1", "b2"])
    _write(tmp_path / "h0" / "eval_x" / "tripod_scores.csv", trip)
    groups = tmp_path / "groups.json"
    groups.write_text(
        json.dumps({"scenes": {s: {"view": s[0]} for s in ("a1", "a2", "b1", "b2")}}),
        encoding="utf-8",
    )
    rows = fl.floor_table(
        [tmp_path / "h0"],
        b=50,
        tripods={"x": "eval_x/tripod_scores.csv"},
        clusters={"x": fl.read_clusters(groups, "view")},
    )
    r = next(r for r in rows if r["population"] == "x" and r["stat"] == "fa_rate")
    assert r["value"] == pytest.approx(0.25)
    assert r["n_clusters"] == 2


def test_cli_writes_csv_and_text(tmp_path, monkeypatch):
    _head(tmp_path / "scorer", "h0", 1.0, 1)
    monkeypatch.setenv("GCONBENCH_RUNS_ROOT", str(tmp_path))
    monkeypatch.setattr(fl, "runs_path", lambda p: tmp_path / p)
    assert fl.main(["--heads", "scorer/h0", "--out", "scorer/floors", "--boot", "20"]) == 0
    assert (tmp_path / "scorer" / "floors" / "floors.csv").is_file()
    text = (tmp_path / "scorer" / "floors" / "floors.txt").read_text(encoding="utf-8")
    assert "dev_tripods" in text and "slope" in text
