"""Check the detection limit on a synthetic ladder of camera displacements.

Each step uses the same content-only pairs as controls. The detection limit
is the smallest step from which the AUROC stays at or above 0.9. Bootstrap
intervals resample scenes."""

from __future__ import annotations

import csv
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")

import numpy as np
import pandas as pd
import pytest

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "scripts"))

import ladder_detection_limit as dl  # noqa: E402
from gconbench.eval import failure_analysis as fa  # noqa: E402
from gconbench.eval.cli import _DEFAULT_METRICS  # noqa: E402
from gconbench.viewer.metric_info import METRIC_INFO  # noqa: E402

STEPS = (0.5, 1.0, 2.0, 5.0, 20.0)
SCENES = [f"sc{i}" for i in range(6)]
LOW, HIGH = "pyiqa_lpips", "pyiqa_ssim"  # lower better, higher better (METRIC_INFO)


# the two statistics
def test_auroc_counts_ties_as_half_and_is_one_when_every_step_pair_is_above():
    assert dl.auroc(np.array([2.0, 3.0]), np.array([0.0, 1.0])) == 1.0
    assert dl.auroc(np.array([0.0, 1.0]), np.array([2.0, 3.0])) == 0.0
    assert dl.auroc(np.array([1.0, 1.0]), np.array([1.0, 1.0])) == 0.5
    assert dl.auroc(np.array([1.0, 3.0]), np.array([2.0])) == 0.5
    assert np.isnan(dl.auroc(np.array([]), np.array([1.0])))
    assert np.isnan(dl.auroc(np.array([1.0]), np.array([])))


def test_auroc_equals_the_panel_auroc_of_failure_analysis_with_ties():
    rng = np.random.default_rng(7)
    for _ in range(20):
        pos = rng.integers(0, 6, size=rng.integers(1, 30)).astype(float)
        neg = rng.integers(0, 6, size=rng.integers(1, 30)).astype(float)
        assert dl.auroc(pos, neg) == pytest.approx(fa._auroc(pos, neg), abs=1e-12)


def test_the_limit_is_the_smallest_step_from_which_the_auroc_stays_above():
    steps = [0.5, 1, 2, 5, 20]
    assert dl.limit_of(steps, [0.5, 0.95, 0.92, 0.99, 1.0]) == 1  # stays from 1 on
    assert dl.limit_of(steps, [0.95, 0.80, 0.92, 0.99, 1.0]) == 2  # a lucky small step is not it
    assert dl.limit_of(steps, [0.9, 0.9, 0.9, 0.9, 0.9]) == 0.5  # "at or above"
    assert dl.limit_of(steps, [1.0, 1.0, 1.0, 1.0, 0.89]) is None  # never: the largest step fails
    assert dl.limit_of(steps, [0.5, 0.6, 0.7, 0.8, 0.95]) == 20


def test_a_step_without_an_auroc_takes_no_part_in_the_limit():
    nan = float("nan")
    steps = [0.5, 1, 2, 5, 20]
    assert dl.limit_of(steps, [0.5, 0.95, nan, 0.99, 1.0]) == 1  # the gap does not break "stays"
    assert dl.limit_of(steps, [0.5, 0.95, 0.92, 0.99, nan]) == 1  # the largest EVALUATED step
    assert dl.limit_of(steps, [0.5, 0.6, 0.7, 0.8, nan]) is None
    assert dl.limit_of(steps, [nan] * 5) is None


def test_the_interval_of_the_limit_takes_draw_values_lower_and_higher_with_never_as_null():
    # 3000 draws: 2 % at 0.5, 60 % at 1, 35 % at 2, 3 % never
    draws = [0.5] * 60 + [1.0] * 1800 + [2.0] * 1050 + [None] * 90
    lo, hi, never = dl.limit_interval(draws)
    assert lo == 1.0  # the 2.5 % point is a drawn step, not an interpolation
    assert hi is None  # more than 2.5 % of the draws have no limit
    assert never == pytest.approx(0.03)
    lo, hi, never = dl.limit_interval([1.0] * 2990 + [2.0] * 10)
    assert (lo, hi, never) == (1.0, 1.0, 0.0)
    lo, hi, never = dl.limit_interval([0.5] * 50 + [1.0] * 2900 + [5.0] * 50)
    assert (lo, hi) == (1.0, 1.0)  # 50 of 3000 (1.7 %) on either side stay outside
    lo, hi, never = dl.limit_interval([0.5] * 100 + [1.0] * 2850 + [5.0] * 50)
    assert (lo, hi) == (0.5, 1.0)  # 100 of 3000 (3.3 %) below: the 2.5 % point is 0.5
    lo, hi, _ = dl.limit_interval([None] * 3000)
    assert lo is None and hi is None


# a metric on a synthetic ladder
def _population(per=8):
    """ladder rows (pair, step, scene), floor rows (pair, scene)."""
    ladder = [(f"L{sc}_{s}_{i}", s, sc) for sc in SCENES for s in (0.0, *STEPS) for i in range(per)]
    floor = [(f"F{sc}_{i}", sc) for sc in SCENES for i in range(per)]
    return ladder, floor


def _values(ladder, floor, rng, gain, noise=1.0, sign=1.0):
    """A reading that grows with the step: floor ~ N(0, noise), step s ~ N(gain * s, noise)."""
    v = {p: sign * rng.normal(0.0, noise) for p, _ in floor}
    v.update({p: sign * rng.normal(gain * s, noise) for p, s, _ in ladder})
    return v


def test_a_sensitive_metric_has_a_small_limit_and_a_blind_one_has_none():
    rng = np.random.default_rng(0)
    ladder, floor = _population()
    sharp = dl.evaluate(ladder, floor, _values(ladder, floor, rng, gain=4.0), True, b=200)
    assert sharp["limit"] in (0.5, 1.0) and sharp["n_neg"] == 48 and sharp["n_clusters"] == 6
    assert [s["step"] for s in sharp["steps"]] == list(STEPS)  # the zero step is no violation
    assert all(s["n"] == 48 for s in sharp["steps"])
    assert all(s["lo"] <= s["auroc"] <= s["hi"] for s in sharp["steps"])
    assert sharp["limit_lo"] <= sharp["limit"] <= sharp["limit_hi"]
    assert sharp["max_step"] == 20.0
    blind = dl.evaluate(ladder, floor, _values(ladder, floor, rng, gain=0.0), True, b=200)
    assert blind["limit"] is None and blind["limit_hi"] is None
    assert all(0.3 < s["auroc"] < 0.7 for s in blind["steps"])


def test_a_higher_is_better_metric_is_turned_round():
    rng = np.random.default_rng(1)
    ladder, floor = _population()
    vals = _values(ladder, floor, rng, gain=4.0, sign=-1.0)  # falls with the violation
    assert dl.evaluate(ladder, floor, vals, False, b=50)["limit"] in (0.5, 1.0)
    assert dl.evaluate(ladder, floor, vals, True, b=50)["limit"] is None


def test_the_reader_orients_every_default_panel_metric_as_failure_analysis_does():
    s = pd.Series([1.0, -2.0, 3.0])
    for m in [x for x in _DEFAULT_METRICS if x != "clean_fid"] + ["geowarp_consistency"]:
        got = dl.oriented(np.array(s), dl.lower_better(m))
        assert np.array_equal(got, fa.orient(m, s).to_numpy()), m
    with pytest.raises(SystemExit, match="METRIC_INFO"):
        dl.lower_better("not_a_registered_metric")


def test_the_interval_resamples_scenes_not_pairs():
    # one scene carries all the signal: an interval over pairs would be narrow, the one over
    # scenes has to span chance and the pooled value
    rng = np.random.default_rng(2)
    ladder, floor = _population()
    vals = {p: rng.normal(0, 1) for p, _ in floor}
    vals.update({p: rng.normal(8.0 if sc == "sc0" else 0.0, 1) for p, s, sc in ladder})
    step = dl.evaluate(ladder, floor, vals, True, b=400)["steps"][-1]
    assert step["hi"] - step["lo"] > 0.15


def test_a_draw_keeps_the_ladder_and_floor_pairs_of_its_scenes_together():
    # floor pairs of scene sc0 are high, its ladder pairs higher; every other scene is flat.
    # Drawn jointly by scene, the AUROC at the top step never falls below 0.5 by much; a
    # ladder-only resampling against a fixed floor would not move with the floor.
    ladder, floor = _population(per=4)
    vals = {p: (10.0 if sc == "sc0" else 0.0) for p, sc in floor}
    vals.update({p: (11.0 if sc == "sc0" else 0.0) for p, s, sc in ladder})
    out = dl.evaluate(ladder, floor, vals, True, b=300)
    top = out["steps"][-1]
    # point: sc0 ladder (4) beats everything; others tie with 5/6 of the floor and lose to sc0
    assert top["auroc"] == pytest.approx(
        dl.auroc(
            np.array([vals[p] for p, s, _ in ladder if s == 20.0]),
            np.array([vals[p] for p, _ in floor]),
        )
    )
    assert top["n_boot"] == 300


def test_steps_with_fewer_than_five_pairs_have_no_auroc():
    rng = np.random.default_rng(5)
    ladder, floor = _population(per=8)
    ladder = [r for r in ladder if not (r[1] == 20.0 and r[2] != "sc0")]  # 8 pairs left
    ladder = [r for r in ladder if not (r[1] == 20.0 and r[0].endswith(("_4", "_5", "_6", "_7")))]
    vals = _values(ladder, floor, rng, gain=4.0)
    out = dl.evaluate(ladder, floor, vals, True, b=100)
    top = out["steps"][-1]
    assert top["step"] == 20.0 and top["n"] == 4
    assert top["auroc"] is None and top["lo"] is None and top["hi"] is None
    assert out["max_step"] == 5.0


def test_pairs_without_a_value_are_dropped_and_counted_and_the_run_is_reproducible():
    rng = np.random.default_rng(3)
    ladder, floor = _population()
    vals = _values(ladder, floor, rng, gain=2.0)
    vals[floor[0][0]] = float("nan")
    vals[next(p for p, s, _ in ladder if s == 5.0)] = float("nan")
    a = dl.evaluate(ladder, floor, vals, True, b=100)
    assert a["n_neg"] == 47 and a["neg_no_value"] == 1
    five = next(s for s in a["steps"] if s["step"] == 5.0)
    assert five["n"] == 47 and five["no_value"] == 1
    assert dl.evaluate(ladder, floor, vals, True, b=100) == a


def test_a_step_or_floor_with_more_than_ten_percent_without_a_value_is_flagged():
    rng = np.random.default_rng(10)
    ladder, floor = _population()  # 48 pairs per step and in the floor
    vals = _values(ladder, floor, rng, gain=4.0)
    for p, _ in floor[:5]:  # 5 of 48 = 10.4 %
        vals[p] = float("nan")
    for p in [p for p, s, _ in ladder if s == 2.0][:4]:  # 4 of 48 = 8.3 %
        vals[p] = float("nan")
    out = dl.evaluate(ladder, floor, vals, True, b=20)
    assert out["neg_no_value"] == 5 and out["neg_flagged"] is True
    two = next(s for s in out["steps"] if s["step"] == 2.0)
    assert two["no_value"] == 4 and two["flagged"] is False
    assert two["no_value_share"] == pytest.approx(4 / 48)


def test_the_secondary_geowarp_reading_counts_a_pair_without_a_value_above_every_value():
    ladder, floor = _population(per=5)
    vals = {p: 0.0 for p, _ in floor}
    vals.update({p: 1.0 for p, _, _ in ladder})
    top = [p for p, s, _ in ladder if s == 20.0]
    for p in top:  # the matcher abstains on every pair of the top step
        vals[p] = float("nan")
    prim = dl.evaluate(ladder, floor, vals, True, b=20)
    sec = dl.evaluate(ladder, floor, vals, True, b=20, no_value="above_all")
    assert next(s for s in prim["steps"] if s["step"] == 20.0)["auroc"] is None  # dropped
    s20 = next(s for s in sec["steps"] if s["step"] == 20.0)
    assert s20["auroc"] == 1.0 and s20["n"] == len(top) and s20["no_value"] == len(top)
    vals[floor[0][0]] = float("nan")  # a floor pair without a value is a false alarm
    sec = dl.evaluate(ladder, floor, vals, True, b=20, no_value="above_all")
    s20 = next(s for s in sec["steps"] if s["step"] == 20.0)
    assert s20["auroc"] == pytest.approx((len(floor) - 1 + 0.5) / len(floor))  # tie at the top
    assert sec["n_neg"] == len(floor) and sec["neg_no_value"] == 1
    with pytest.raises(ValueError):
        dl.evaluate(ladder, floor, vals, True, b=20, no_value="something_else")


def test_only_geowarp_has_the_secondary_reading():
    assert frozenset({"geowarp_consistency"}) == dl.NO_VALUE_ABOVE_ALL


# files in, record out
RECIPES = ("intrinsic_albedo", "intrinsic_relight")


def _write_manifests(tmp_path, ladder, floor, *, content=None, base=None):
    with (tmp_path / "ladder.jsonl").open("w", encoding="utf-8") as f:
        for p, s, sc in ladder:
            prov = {
                "flow_target": f"{s:.4f}",
                "scene": sc,
                "control_polarity": "negative",
                "hole_frac_base": f"{(base or {}).get(p, 0.0):.4f}",
            }
            if content is not None:
                prov["content"] = content(p)
            f.write(json.dumps({"pair_id": p, "provenance": prov}) + "\n")
    with (tmp_path / "floor.jsonl").open("w", encoding="utf-8") as f:
        for i, (p, sc) in enumerate(floor):
            prov = {"scene": sc, "control_polarity": "positive", "recipe": RECIPES[i % 2]}
            f.write(json.dumps({"pair_id": p, "provenance": prov}) + "\n")


def _write_eval(path, rows_by_metric, *, first_error=True):
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["pair_id", "metric", "value", "skipped", "reason", "certainty_coverage",
                    "certainty_coverage_ba"])  # fmt: skip
        for m, vals in rows_by_metric.items():
            first = first_error
            for p, v in vals.items():
                if first:  # an earlier failed attempt of the same cell: the last row counts
                    w.writerow([p, m, "", "True", "error: first attempt", "nan", "nan"])
                    first = False
                w.writerow([p, m, f"{v:.6f}", "False", "", "nan", "nan"])


def _files(tmp_path, metrics=(LOW, HIGH), **kw):
    rng = np.random.default_rng(4)
    ladder, floor = _population()
    _write_manifests(tmp_path, ladder, floor, **kw)
    by = {
        m: _values(ladder, floor, rng, gain=4.0, sign=1.0 if METRIC_INFO[m].lower_better else -1.0)
        for m in metrics
    }
    _write_eval(tmp_path / "eval.csv", by)
    return [
        "--ladder-manifest", str(tmp_path / "ladder.jsonl"),
        "--floor-manifest", str(tmp_path / "floor.jsonl"),
        "--eval", str(tmp_path / "eval.csv"),
        "--label", "synthetic", "--boot", "100",
    ]  # fmt: skip


@pytest.fixture
def main_floor(monkeypatch):
    """Use albedo as the reference floor for the synthetic report."""
    monkeypatch.setattr(dl, "MAIN_FLOOR", "albedo")


def _rec(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def test_main_refuses_to_run_before_the_main_floor_is_pinned(tmp_path, monkeypatch):
    monkeypatch.setattr(dl, "MAIN_FLOOR", None)
    args = _files(tmp_path)
    with pytest.raises(SystemExit, match="main floor"):
        dl.main([*args, "--out", str(tmp_path / "x.json")])
    assert not (tmp_path / "x.json").exists()


def test_main_writes_one_record_and_refuses_to_overwrite_it(tmp_path, main_floor):
    args = _files(tmp_path)
    out = tmp_path / "rec" / "limit.json"
    dl.main([*args, "--out", str(out)])
    rec = _rec(out)
    assert rec["schema"] == "ladder_detection_limit/1" and rec["threshold"] == 0.9
    assert rec["steps"] == list(STEPS) and rec["cluster"] == "scene" and rec["bootstrap_B"] == 100
    assert rec["bootstrap_seed"] == 0 and rec["n_clusters"] == 6 and rec["min_step_n"] == 5
    assert rec["negatives"] == "content_only_floor" and rec["min_clusters"] == 5
    assert rec["main_floor"] == "albedo" and rec["no_value_flag_share"] == 0.1
    assert rec["step_field"] == "flow_target" and rec["anchors"] == "excluded"
    assert rec["hole_filter"] == {"field": "hole_frac_base", "max": 0.05}
    assert rec["content"] is None
    assert rec["ladder_manifest"]["sha256"] == dl.sha256(tmp_path / "ladder.jsonl")
    assert rec["floor_manifest"]["sha256"] == dl.sha256(tmp_path / "floor.jsonl")
    assert [e["sha256"] for e in rec["eval_files"]] == [dl.sha256(tmp_path / "eval.csv")]
    got = [(m["metric"], m["negatives"]) for m in rec["metrics"]]
    assert got == [(m, f) for m in (LOW, HIGH) for f in ("albedo", "relight", "pooled")]
    assert all(m["reading"] == "primary" and m["ladder_rows"] == "all" for m in rec["metrics"])
    assert [m["n_neg"] for m in rec["metrics"][:3]] == [24, 24, 48]
    main = [(m["metric"], m["negatives"]) for m in rec["metrics"] if m["main"]]
    assert main == [(LOW, "albedo"), (HIGH, "albedo")]
    assert all(m["limit"] in (0.5, 1.0) for m in rec["metrics"])
    assert {m["metric"]: m["lower_better"] for m in rec["metrics"]} == {LOW: True, HIGH: False}
    with pytest.raises(SystemExit, match="exists"):
        dl.main([*args, "--out", str(out)])
    out2 = tmp_path / "again.json"
    dl.main([*args, "--out", str(out2)])
    assert out2.read_bytes() == out.read_bytes()  # no timestamp, the same inputs give the same file
    assert "NaN" not in out.read_text(encoding="utf-8")  # strict JSON


def test_every_floor_reading_is_the_same_statistic_on_its_own_floor_pairs(tmp_path, main_floor):
    args = _files(tmp_path, metrics=(LOW,))
    dl.main([*args, "--out", str(tmp_path / "r.json")])
    rec = _rec(tmp_path / "r.json")
    groups, _ = dl.read_population(tmp_path / "ladder.jsonl", tmp_path / "floor.jsonl")
    vals = dl.read_values([tmp_path / "eval.csv"], LOW, dl.population_of(groups))
    for g, e in zip(groups, rec["metrics"], strict=True):
        assert g["negatives"] == e["negatives"]
        want = dl.evaluate(g["steps"], g["negatives_rows"], vals, True, b=100)
        assert {k: e[k] for k in want} == json.loads(json.dumps(want))


def test_anchors_and_sky_heavy_ladder_rows_never_enter(tmp_path):
    ladder, floor = _population()
    base = {p: 0.2 for p, s, sc in ladder if sc == "sc5"}  # one sky-heavy scene
    _write_manifests(tmp_path, ladder, floor, base=base)
    groups, info = dl.read_population(tmp_path / "ladder.jsonl", tmp_path / "floor.jsonl")
    assert [g["negatives"] for g in groups] == ["albedo", "relight", "pooled"]
    for g in groups:
        assert all(s > 0 for _, s, _ in g["steps"])
        assert {sc for _, _, sc in g["steps"]} == set(SCENES) - {"sc5"}
        assert len(g["steps"]) == 5 * len(STEPS) * 8
    assert [len(g["negatives_rows"]) for g in groups] == [24, 24, 48]
    assert info["content"] is None


def test_the_floor_manifest_must_hold_both_recipes_and_nothing_else(tmp_path):
    ladder, floor = _population()
    _write_manifests(tmp_path, ladder, floor)
    rows = (tmp_path / "floor.jsonl").read_text(encoding="utf-8").splitlines()
    only_albedo = [r for r in rows if "intrinsic_albedo" in r]
    (tmp_path / "floor.jsonl").write_text("\n".join(only_albedo) + "\n", encoding="utf-8")
    with pytest.raises(SystemExit, match="intrinsic_relight"):
        dl.read_population(tmp_path / "ladder.jsonl", tmp_path / "floor.jsonl")
    other = [r.replace("intrinsic_albedo", "intrinsic_sepia") for r in rows]
    (tmp_path / "floor.jsonl").write_text("\n".join(other) + "\n", encoding="utf-8")
    with pytest.raises(SystemExit, match="intrinsic_sepia"):
        dl.read_population(tmp_path / "ladder.jsonl", tmp_path / "floor.jsonl")


def test_main_refuses_a_pair_without_a_row_or_with_an_error_row_last(tmp_path, main_floor):
    args = _files(tmp_path)
    rows = (tmp_path / "eval.csv").read_text(encoding="utf-8").split("\n")
    kept = [r for r in rows if not (r.startswith("Fsc0_0," + LOW + ",") and "error" not in r)]
    (tmp_path / "eval.csv").write_text("\n".join(kept), encoding="utf-8")  # error row stays last
    with pytest.raises(SystemExit, match=LOW):
        dl.main([*args, "--out", str(tmp_path / "a.json")])
    kept = [r for r in rows if not r.startswith("Fsc0_0," + LOW + ",")]
    (tmp_path / "eval.csv").write_text("\n".join(kept), encoding="utf-8")  # no row at all
    with pytest.raises(SystemExit, match=LOW):
        dl.main([*args, "--out", str(tmp_path / "b.json")])
    assert not (tmp_path / "a.json").exists() and not (tmp_path / "b.json").exists()


def test_main_refuses_a_skip_row_and_names_its_reason(tmp_path, main_floor):
    # Five wrappers write every exception as a skip
    args = _files(tmp_path)
    with (tmp_path / "eval.csv").open("a", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["Fsc1_3", LOW, "", "True", "MEt3R backbone unavailable (OOM)", "nan", "nan"])
    with pytest.raises(SystemExit, match="backbone unavailable"):
        dl.main([*args, "--out", str(tmp_path / "s.json")])
    assert not (tmp_path / "s.json").exists()


def test_main_drops_and_counts_a_value_that_is_not_finite(tmp_path, main_floor):
    args = _files(tmp_path)
    with (tmp_path / "eval.csv").open("a", newline="", encoding="utf-8") as f:
        # floor row 11 (Fsc1_3) is a relight pair: the recipes alternate by row
        csv.writer(f).writerow(["Fsc1_3", LOW, "nan", "False", "", "nan", "nan"])
    dl.main([*args, "--out", str(tmp_path / "r.json")])
    rec = _rec(tmp_path / "r.json")
    by = {m["negatives"]: m for m in rec["metrics"] if m["metric"] == LOW}
    assert (by["pooled"]["n_neg"], by["pooled"]["neg_no_value"]) == (47, 1)
    assert (by["relight"]["n_neg"], by["relight"]["neg_no_value"]) == (23, 1)
    assert (by["albedo"]["n_neg"], by["albedo"]["neg_no_value"]) == (24, 0)


def test_main_refuses_a_metric_without_a_direction(tmp_path, main_floor):
    rng = np.random.default_rng(6)
    args = _files(tmp_path)
    ladder, floor = _population()
    _write_eval(tmp_path / "extra.csv", {"made_up_metric": _values(ladder, floor, rng, 1.0)})
    with pytest.raises(SystemExit, match="made_up_metric"):
        dl.main([*args, "--eval", str(tmp_path / "extra.csv"), "--out", str(tmp_path / "x.json")])


def test_a_second_eval_file_adds_a_metric_without_a_change(tmp_path, main_floor):
    rng = np.random.default_rng(8)
    args = _files(tmp_path)
    ladder, floor = _population()
    _write_eval(tmp_path / "eval_geowarp.csv",
                {"geowarp_consistency": _values(ladder, floor, rng, 4.0)})  # fmt: skip
    dl.main(
        [*args, "--eval", str(tmp_path / "eval_geowarp.csv"), "--out", str(tmp_path / "g.json")]
    )
    rec = _rec(tmp_path / "g.json")
    gw = [
        (m["reading"], m["negatives"])
        for m in rec["metrics"]
        if m["metric"] == "geowarp_consistency"
    ]
    assert gw == [(r, f) for f in ("albedo", "relight", "pooled")
                  for r in ("primary", "no_value_above_all")]  # fmt: skip
    assert [m["metric"] for m in rec["metrics"]][-6:] == [LOW] * 3 + [HIGH] * 3
    assert len(rec["eval_files"]) == 2
    mains = [m for m in rec["metrics"] if m["main"]]
    assert [(m["metric"], m["reading"]) for m in mains] == [
        ("geowarp_consistency", "primary"), (LOW, "primary"), (HIGH, "primary")
    ]  # fmt: skip


def test_main_refuses_a_cell_held_by_two_eval_files(tmp_path, main_floor):
    args = _files(tmp_path)
    (tmp_path / "copy.csv").write_bytes((tmp_path / "eval.csv").read_bytes())
    with pytest.raises(SystemExit, match="two eval files"):
        dl.main([*args, "--eval", str(tmp_path / "copy.csv"), "--out", str(tmp_path / "c.json")])


def test_a_joint_ladder_reads_each_kind_against_its_own_floor(tmp_path, main_floor):
    # the joint ladder: its pairs in its own file, the floor in the plain file
    rng = np.random.default_rng(9)
    ladder, floor = _population()
    kind = {p: ("albedo" if i % 2 == 0 else "relight") for i, (p, _, _) in enumerate(ladder)}
    _write_manifests(tmp_path, ladder, floor, content=lambda p: kind[p])
    v = _values(ladder, floor, rng, gain=4.0)
    _write_eval(tmp_path / "plain.csv", {LOW: {p: v[p] for p, _ in floor}})
    _write_eval(tmp_path / "joint.csv", {LOW: {p: v[p] for p, _, _ in ladder}})
    dl.main([
        "--ladder-manifest", str(tmp_path / "ladder.jsonl"),
        "--floor-manifest", str(tmp_path / "floor.jsonl"),
        "--eval", str(tmp_path / "joint.csv"), "--eval", str(tmp_path / "plain.csv"),
        "--label", "joint", "--boot", "50", "--out", str(tmp_path / "j.json"),
    ])  # fmt: skip
    rec = _rec(tmp_path / "j.json")
    assert rec["content"] == ["albedo", "relight"]
    got = [(m["negatives"], m["ladder_rows"], m["n_neg"]) for m in rec["metrics"]]
    assert got == [
        ("albedo", "content=albedo", 24),
        ("relight", "content=relight", 24),
        ("pooled", "all", 48),
    ]
    n_moved = sum(1 for p, s, _ in ladder if s > 0)
    assert [sum(s["n"] for s in m["steps"]) for m in rec["metrics"]] == [
        n_moved // 2, n_moved // 2, n_moved
    ]  # fmt: skip
    assert [m["main"] for m in rec["metrics"]] == [True, False, False]


def test_the_reader_refuses_a_mixed_ladder_and_wrong_polarities(tmp_path):
    ladder, floor = _population()
    _write_manifests(tmp_path, ladder, floor, content=lambda p: "albedo")
    lines = (tmp_path / "ladder.jsonl").read_text(encoding="utf-8").splitlines()
    r = json.loads(lines[0])
    del r["provenance"]["content"]
    (tmp_path / "ladder.jsonl").write_text(
        "\n".join([json.dumps(r), *lines[1:]]) + "\n", encoding="utf-8"
    )
    with pytest.raises(SystemExit, match="content"):
        dl.read_population(tmp_path / "ladder.jsonl", tmp_path / "floor.jsonl")
    _write_manifests(tmp_path, ladder, floor)
    with pytest.raises(SystemExit, match="negative"):  # floor passed as ladder
        dl.read_population(tmp_path / "floor.jsonl", tmp_path / "ladder.jsonl")
    with pytest.raises(SystemExit, match="positive"):  # ladder passed as floor
        dl.read_population(tmp_path / "ladder.jsonl", tmp_path / "ladder.jsonl")


def test_the_reference_reading_reads_the_steps_against_the_identity_anchors(tmp_path):
    ladder, floor = _population()
    base = {p: 0.3 for p, s, sc in ladder if sc == "sc5"}  # one sky-heavy scene, anchors too
    _write_manifests(tmp_path, ladder, floor, base=base)
    groups, info = dl.read_population(tmp_path / "ladder.jsonl", None, negatives="anchors")
    assert [g["negatives"] for g in groups] == ["identity_anchors"]
    g = groups[0]
    assert all(s > 0 for _, s, _ in g["steps"]) and len(g["steps"]) == 5 * len(STEPS) * 8
    anchors = g["negatives_rows"]
    assert len(anchors) == 5 * 8 and all("_0.0_" in p for p, _ in anchors)
    assert info["negatives"] == "identity_anchors" and info["floor_manifest"] is None
    groups2, _ = dl.read_population(
        tmp_path / "ladder.jsonl", None, negatives="anchors", hole_filter=False
    )
    assert len(groups2[0]["negatives_rows"]) == 6 * 8
    assert len(groups2[0]["steps"]) == 6 * len(STEPS) * 8
    with pytest.raises(SystemExit, match="floor"):
        dl.read_population(tmp_path / "ladder.jsonl", tmp_path / "floor.jsonl", negatives="anchors")
    with pytest.raises(SystemExit, match="floor"):
        dl.read_population(tmp_path / "ladder.jsonl", None, negatives="floor")


def test_a_joint_ladder_reads_its_anchors_kind_by_kind_and_pooled(tmp_path):
    ladder, floor = _population()
    kind = {p: ("albedo" if i % 2 == 0 else "relight") for i, (p, _, _) in enumerate(ladder)}
    _write_manifests(tmp_path, ladder, floor, content=lambda p: kind[p])
    groups, _ = dl.read_population(tmp_path / "ladder.jsonl", None, negatives="anchors")
    assert [(g["negatives"], g["ladder_rows"]) for g in groups] == [
        ("identity_anchors_albedo", "content=albedo"),
        ("identity_anchors_relight", "content=relight"),
        ("identity_anchors_pooled", "all"),
    ]
    for g in groups[:2]:
        k = g["ladder_rows"].split("=")[1]
        assert all(kind[p] == k for p, _, _ in g["steps"])
        assert all(kind[p] == k for p, _ in g["negatives_rows"])


def test_main_writes_the_reference_reading_with_its_own_label(tmp_path, main_floor):
    args = _files(tmp_path)
    i = args.index("--floor-manifest")
    ref = [*args[:i], *args[i + 2 :], "--negatives", "anchors"]
    dl.main([*ref, "--out", str(tmp_path / "ref.json")])
    rec = _rec(tmp_path / "ref.json")
    assert rec["negatives"] == "identity_anchors" and rec["floor_manifest"] is None
    assert rec["anchors"] == "negatives" and rec["reading_role"].startswith("reference")
    assert all(m["n_neg"] == 48 and not m["main"] for m in rec["metrics"])
    assert [m["negatives"] for m in rec["metrics"]] == ["identity_anchors"] * 2


def test_below_five_clusters_the_intervals_are_empty_and_flagged():
    rng = np.random.default_rng(11)
    ladder = [(f"L{sc}_{s}_{i}", s, sc) for sc in SCENES[:4] for s in STEPS for i in range(5)]
    floor = [(f"F{sc}_{i}", sc) for sc in SCENES[:4] for i in range(5)]
    vals = _values(ladder, floor, rng, gain=4.0)
    out = dl.evaluate(ladder, floor, vals, True, b=50)
    assert out["n_clusters"] == 4 and out["too_few_clusters"] is True
    assert out["limit"] is not None  # the point estimate stays
    assert out["limit_lo"] is None and out["limit_hi"] is None and out["share_never"] is None
    assert all(s["lo"] is None and s["hi"] is None and s["n_boot"] == 0 for s in out["steps"])


def test_holicity_rows_are_clustered_by_panorama(tmp_path):
    crops = ["panoA_LD_000_05", "panoA_LD_090_05", "pano-B_x_HD_180_10"]
    with (tmp_path / "h.jsonl").open("w", encoding="utf-8") as f:
        for c in crops:
            for s in (0.0, 1.0):
                prov = {"flow_target": f"{s:.4f}", "crop_id": c, "control_polarity": "negative",
                        "hole_frac_base": "0.0000", "scene_key": f"holicity_warp/{c}"}  # fmt: skip
                f.write(json.dumps({"pair_id": f"{c}_{s}", "provenance": prov}) + "\n")
    groups, info = dl.read_population(tmp_path / "h.jsonl", None, negatives="anchors")
    assert info["cluster"] == "holicity_panorama"
    assert {c for _, _, c in groups[0]["steps"]} == {"panoA", "pano-B_x"}
    assert {c for _, c in groups[0]["negatives_rows"]} == {"panoA", "pano-B_x"}


def test_the_main_floor_is_albedo_as_decided_on_2026_11_16():
    assert dl.MAIN_FLOOR == "albedo"


def test_with_equal_floors_the_pooled_auroc_is_the_mean_of_the_two_kinds():
    # 77 albedo and 77 relight negatives,
    # so the pooled AUROC lies between the two per-kind AUROCs, at their mean
    rng = np.random.default_rng(12)
    pos = rng.normal(1.0, 1.0, 39)
    albedo = rng.normal(0.8, 1.0, 77)
    relight = rng.normal(0.0, 1.0, 77)
    pooled = dl.auroc(pos, np.concatenate([albedo, relight]))
    a, r = dl.auroc(pos, albedo), dl.auroc(pos, relight)
    assert pooled == pytest.approx((a + r) / 2, abs=1e-12)
    assert min(a, r) <= pooled <= max(a, r)


def test_main_refuses_a_manifest_that_differs_from_its_expected_sha256(tmp_path, main_floor):
    args = _files(tmp_path)
    good_l = dl.sha256(tmp_path / "ladder.jsonl")
    good_f = dl.sha256(tmp_path / "floor.jsonl")
    pins = ["--expect-ladder-sha256", good_l, "--expect-floor-sha256", good_f]
    dl.main([*args, *pins, "--out", str(tmp_path / "ok.json")])
    with pytest.raises(SystemExit, match="sha256"):
        dl.main([*args, "--expect-ladder-sha256", "0" * 64, "--out", str(tmp_path / "x.json")])
    with pytest.raises(SystemExit, match="sha256"):
        dl.main([*args, "--expect-floor-sha256", "0" * 64, "--out", str(tmp_path / "y.json")])
    assert not (tmp_path / "x.json").exists() and not (tmp_path / "y.json").exists()


def test_clusters_are_counted_before_values_are_dropped():
    rng = np.random.default_rng(13)
    ladder, floor = _population()
    vals = _values(ladder, floor, rng, gain=4.0)
    for p, _, sc in ladder:  # scene sc5 has no value on any ladder pair
        if sc == "sc5":
            vals[p] = float("nan")
    for p, sc in floor:
        if sc == "sc5":
            vals[p] = float("nan")
    out = dl.evaluate(ladder, floor, vals, True, b=20)
    assert out["n_clusters"] == 6  # sc5 is still a cluster of the reading


def test_boot_zero_writes_null_intervals(tmp_path, main_floor):
    args = _files(tmp_path)
    i = args.index("--boot")
    args[i + 1] = "0"
    dl.main([*args, "--out", str(tmp_path / "b0.json")])
    rec = _rec(tmp_path / "b0.json")
    assert all(m["share_never"] is None and m["limit_lo"] is None for m in rec["metrics"])


def test_a_limit_outside_its_own_interval_is_marked():
    assert dl.outside_interval(1.0, 2.0, 5.0) is True  # below the 2.5 % point
    assert dl.outside_interval(8.0, 2.0, 5.0) is True
    assert dl.outside_interval(2.0, 2.0, 5.0) is False
    assert dl.outside_interval(2.0, 1.0, None) is False  # upper end "never"
    assert dl.outside_interval(None, 1.0, 5.0) is True  # never at the point, finite upper end
    assert dl.outside_interval(None, None, None) is False  # never, and never in every draw
    assert dl.outside_interval(160.0, None, None) is True  # a limit no draw reproduces
    assert dl.outside_interval(None, 1.0, None) is False
    rng = np.random.default_rng(0)
    ladder, floor = _population()
    out = dl.evaluate(ladder, floor, _values(ladder, floor, rng, gain=4.0), True, b=50)
    assert out["limit_outside_interval"] is False


def test_a_draw_evaluates_only_the_steps_that_have_an_auroc_at_the_point():
    # The 20 px step has 4 pairs (no AUROC at the
    # point); duplicated in a draw it must not reach 5 pairs and decide that draw's limit
    ladder = [(f"L{sc}_{s}_{i}", s, sc) for sc in SCENES for s in (0.5, 1.0, 2.0) for i in range(5)]
    ladder += [(f"Ltop_{i}", 20.0, SCENES[i]) for i in range(4)]
    floor = [(f"F{sc}_{i}", sc) for sc in SCENES for i in range(5)]
    vals = {p: 0.0 for p, _ in floor}
    vals.update({p: 0.0 for p, s, _ in ladder if s < 20.0})  # ties: AUROC 0.5
    vals.update({p: 9.0 for p, s, _ in ladder if s == 20.0})
    out = dl.evaluate(ladder, floor, vals, True, b=300)
    top = next(s for s in out["steps"] if s["step"] == 20.0)
    assert top["auroc"] is None and top["n_boot"] == 0
    assert out["limit"] is None and out["share_never"] == 1.0
    assert out["limit_lo"] is None and out["limit_hi"] is None
