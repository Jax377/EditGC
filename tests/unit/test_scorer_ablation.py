"""Check selection of the scorer variant on small tables with known AUROCs."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
import pytest

from gconbench.scorer import ablation as ab
from gconbench.scorer.evaluation import auroc

ORDER = (("AB", "BA"), ("SYM",), ("FUSE",))


# statistics


def test_fast_auroc_is_the_evaluation_modules_auroc():
    rng = np.random.default_rng(0)
    for _ in range(20):
        p = rng.integers(0, 6, size=rng.integers(1, 40)).astype(float)  # many ties
        n = rng.integers(0, 6, size=rng.integers(1, 40)).astype(float)
        assert ab.fast_auroc(p, n) == pytest.approx(auroc(p, n), abs=1e-12)
    assert ab.fast_auroc([2, 3], [1, 2]) == pytest.approx(3.5 / 4)
    assert np.isnan(ab.fast_auroc([], [1.0]))
    with pytest.raises(ValueError, match="finite"):
        ab.fast_auroc([np.nan], [1.0])


def test_boot_both_draws_scenes_then_pairs_of_each_class():
    scene = np.array(["a"] * 5 + ["b"] * 3 + ["c"] * 4)
    positive = np.array([1, 1, 1, 0, 0, 1, 0, 0, 1, 1, 1, 0], dtype=bool)
    n_pos = {"a": 3, "b": 1, "c": 3}
    n_neg = {"a": 2, "b": 2, "c": 1}
    draws = list(ab.boot_both(scene, positive, 200, seed=1))
    assert len(draws) == 200
    sizes = set()
    for pi, ni in draws:
        assert positive[pi].all() and not positive[ni].any()
        # a scene drawn k times brings k times its positives and k times its negatives
        for s in "abc":
            k, r = divmod(int((scene[pi] == s).sum()), n_pos[s])
            assert r == 0 and int((scene[ni] == s).sum()) == k * n_neg[s]
        assert sum((scene[pi] == s).sum() // n_pos[s] for s in "abc") == 3  # three scenes drawn
        sizes.add(len(pi))
    assert len(sizes) > 1  # scenes are resampled, so the draw size varies
    again = list(ab.boot_both(scene, positive, 200, seed=1))
    assert all(
        np.array_equal(a[0], b[0]) and np.array_equal(a[1], b[1])
        for a, b in zip(draws, again, strict=True)
    )
    # pairs inside a scene are resampled too: some draw repeats a positive of scene a
    assert any(
        len(set(pi[scene[pi] == "a"].tolist())) < (scene[pi] == "a").sum() for pi, _ in draws
    )


# the rule


def _cmp(point, cis=None, domain=None, guard=None):
    """Every ordered pair; ``cis`` and ``domain`` give (x, y) -> interval for the pair as
    named, the reverse pair gets the mirrored interval."""
    out = {}
    cis, domain, guard = cis or {}, domain or {}, guard or {}
    for x in point:
        for y in point:
            if x == y:
                continue
            d = point[x] - point[y]

            def get(table, default, x=x, y=y):
                if (x, y) in table:
                    return table[x, y]
                if (y, x) in table:
                    v = table[y, x]
                    if isinstance(v, dict):
                        return {k: (-hi, -lo) for k, (lo, hi) in v.items()}
                    return (-v[1], -v[0])
                return default

            out[x, y] = ab.Comparison(
                x=x,
                y=y,
                diff=d,
                ci=get(cis, (d - 0.05, d + 0.05)),
                domain_diff={"multilum": d, "hypersim": d},
                domain_ci=get(
                    domain, {"multilum": (d - 0.05, d + 0.05), "hypersim": (d - 0.05, d + 0.05)}
                ),
                guard_diff={"p95": 0.0, "rate": 0.0},
                guard_ci=get(guard, {"p95": (-0.1, 0.1), "rate": (-0.1, 0.1)}),
            )
    return out


def test_all_ties_go_to_the_better_single_direction():
    point = {"AB": 0.90, "BA": 0.91, "SYM": 0.92, "FUSE": 0.93}
    v = ab.decide(point, dict.fromkeys(point, 0.0), _cmp(point), ORDER)
    assert (v.winner, v.status, v.beats) == ("BA", "decided", ())
    assert all(r.startswith("tie") for r in v.readings.values()) and len(v.readings) == 6


def test_a_more_complex_arm_is_taken_only_when_it_beats_the_simpler_ones():
    point = {"AB": 0.80, "BA": 0.82, "SYM": 0.90, "FUSE": 0.905}
    cis = {("SYM", "AB"): (0.06, 0.14), ("SYM", "BA"): (0.04, 0.12),
           ("FUSE", "AB"): (0.06, 0.15), ("FUSE", "BA"): (0.04, 0.13)}  # fmt: skip
    v = ab.decide(point, dict.fromkeys(point, 0.01), _cmp(point, cis), ORDER)
    # FUSE and SYM both beat the single directions; FUSE does not beat SYM: SYM is simpler
    assert v.winner == "SYM"
    assert set(v.beats) == {("SYM", "AB"), ("SYM", "BA"), ("FUSE", "AB"), ("FUSE", "BA")}
    cis["FUSE", "SYM"] = (0.001, 0.009)
    assert ab.decide(point, dict.fromkeys(point, 0.001), _cmp(point, cis), ORDER).winner == "FUSE"


def test_the_simplest_unbeaten_arm_wins_when_ties_are_not_transitive():
    """FUSE beats both single directions, SYM ties with everything: no arm beats SYM, and
    SYM is simpler than FUSE."""
    point = {"AB": 0.80, "BA": 0.80, "SYM": 0.84, "FUSE": 0.88}
    cis = {("FUSE", "AB"): (0.02, 0.14), ("FUSE", "BA"): (0.02, 0.14)}
    v = ab.decide(point, dict.fromkeys(point, 0.0), _cmp(point, cis), ORDER)
    assert v.winner == "SYM" and set(v.beats) == {("FUSE", "AB"), ("FUSE", "BA")}


def test_an_unbeaten_single_direction_is_taken_even_with_the_lower_number():
    """The simplest arm that no other arm beats is
    taken, also when it is the single direction with the lower deciding number. Here SYM
    beats BA; its lead over AB is larger but inside AB's wide seed range, so no arm beats
    AB, and AB is taken."""
    point = {"AB": 0.80, "BA": 0.84, "SYM": 0.90, "FUSE": 0.85}
    cis = {("SYM", "AB"): (0.04, 0.16), ("SYM", "BA"): (0.02, 0.10)}
    rng = {"AB": 0.12, "BA": 0.0, "SYM": 0.01, "FUSE": 0.0}
    v = ab.decide(point, rng, _cmp(point, cis), ORDER)
    assert "seed range" in v.readings["SYM vs AB"]
    assert ("SYM", "BA") in v.beats and not any(y == "AB" for _, y in v.beats)
    assert v.winner == "AB"


def test_a_lead_over_the_worse_single_direction_alone_changes_nothing():
    """FUSE is significantly ahead of BA only; nothing beats AB, the better single
    direction: AB is taken (case of the audit of 2026-11-16)."""
    point = {"AB": 0.84, "BA": 0.80, "SYM": 0.85, "FUSE": 0.87}
    cis = {("FUSE", "BA"): (0.02, 0.12)}
    v = ab.decide(point, dict.fromkeys(point, 0.01), _cmp(point, cis), ORDER)
    assert v.beats == (("FUSE", "BA"),) and v.winner == "AB"


def test_a_difference_inside_the_seed_range_of_either_arm_is_a_tie():
    point = {"AB": 0.80, "BA": 0.70, "SYM": 0.83, "FUSE": 0.60}
    cis = {("SYM", "AB"): (0.01, 0.05), ("SYM", "BA"): (0.09, 0.17), ("AB", "BA"): (0.05, 0.15),
           ("SYM", "FUSE"): (0.2, 0.3), ("AB", "FUSE"): (0.1, 0.3), ("BA", "FUSE"): (0.05, 0.15)}  # fmt: skip
    rng = {"AB": 0.04, "BA": 0.0, "SYM": 0.01, "FUSE": 0.0}
    v = ab.decide(point, rng, _cmp(point, cis), ORDER)
    # SYM - AB = 0.03 has an interval above 0 but is smaller than AB's seed range 0.04
    assert "inside the seed range" in v.readings["SYM vs AB"] and v.winner == "AB"
    assert ab.decide(point, dict(rng, AB=0.02), _cmp(point, cis), ORDER).winner == "SYM"


def test_disagreeing_domains_stop_the_rule():
    point = {"AB": 0.80, "BA": 0.80, "SYM": 0.81, "FUSE": 0.81}
    domain = {("SYM", "AB"): {"multilum": (0.02, 0.06), "hypersim": (-0.05, -0.01)}}
    v = ab.decide(point, dict.fromkeys(point, 0.0), _cmp(point, domain=domain), ORDER)
    assert v.winner is None and v.status == "domains disagree"
    assert "SYM vs AB" in v.notes[0]
    # one interval above 0 and the other merely including 0 is no disagreement
    domain = {("SYM", "AB"): {"multilum": (0.02, 0.06), "hypersim": (-0.05, 0.01)}}
    assert ab.decide(point, dict.fromkeys(point, 0.0), _cmp(point, domain=domain), ORDER).winner


def test_the_guard_stops_a_more_complex_arm_and_only_that():
    point = {"AB": 0.80, "BA": 0.70, "SYM": 0.90, "FUSE": 0.60}
    cis = {("SYM", "AB"): (0.06, 0.14), ("SYM", "BA"): (0.1, 0.3), ("AB", "BA"): (0.05, 0.15),
           ("SYM", "FUSE"): (0.2, 0.4), ("AB", "FUSE"): (0.1, 0.3), ("BA", "FUSE"): (0.05, 0.15)}  # fmt: skip
    zero = dict.fromkeys(point, 0.0)
    assert ab.decide(point, zero, _cmp(point, cis), ORDER).winner == "SYM"
    worse = {("SYM", "AB"): {"p95": (0.5, 2.0), "rate": (-0.1, 0.2)}}
    v = ab.decide(point, zero, _cmp(point, cis, guard=worse), ORDER)
    # SYM is ahead of everything, but its guard is above the better single arm's: the rule
    # is applied again without SYM (the original rule: "the better single arm is taken")
    assert v.winner == "AB" and v.vetoed == (("SYM", "AB"),)
    assert v.readings["SYM vs AB"] == "SYM beats AB"  # the reading of the number stays
    assert any("SYM" in n and "guard" in n for n in v.notes)
    # the simpler arm's guard being worse is not part of the rule: reported as a note
    worse = {("AB", "SYM"): {"p95": (0.5, 2.0), "rate": (-0.1, 0.2)}}
    cis2 = dict(cis)
    cis2["SYM", "AB"] = (-0.02, 0.14)
    v = ab.decide(point, zero, _cmp(point, cis2, guard=worse), ORDER)
    assert v.winner == "AB" and v.vetoed == () and len(v.notes) == 1 and "SYM" in v.notes[0]


def test_the_guard_is_read_against_the_better_arm_of_each_simpler_class():
    """The original rule compares SYM's guard with the better single arm's, not with
    every arm."""
    zero = dict.fromkeys(("AB", "BA", "SYM", "FUSE"), 0.0)
    # (a) SYM and FUSE both beat the single directions and tie with each other. SYM's
    # guard is significantly above BA's (the better single arm): SYM must not be taken,
    # although another arm (FUSE) also beats BA. Without SYM, FUSE is the arm.
    point = {"AB": 0.80, "BA": 0.84, "SYM": 0.88, "FUSE": 0.90}
    cis = {("SYM", "AB"): (0.04, 0.12), ("SYM", "BA"): (0.01, 0.07),
           ("FUSE", "AB"): (0.06, 0.14), ("FUSE", "BA"): (0.02, 0.10)}  # fmt: skip
    assert ab.decide(point, zero, _cmp(point, cis), ORDER).winner == "SYM"
    worse = {("SYM", "BA"): {"p95": (0.3, 1.5), "rate": (-0.05, 0.1)}}
    v = ab.decide(point, zero, _cmp(point, cis, guard=worse), ORDER)
    assert v.winner == "FUSE" and v.vetoed == (("SYM", "BA"),)
    # and if FUSE's guard is above BA's as well, the better single arm is what is left
    worse["FUSE", "BA"] = {"p95": (0.3, 1.5), "rate": (-0.05, 0.1)}
    v = ab.decide(point, zero, _cmp(point, cis, guard=worse), ORDER)
    assert v.winner == "BA" and v.vetoed == (("SYM", "BA"), ("FUSE", "BA"))

    # (b) SYM beats both single directions; its guard is above AB's only, and AB is the
    # worse single arm: SYM is kept, the difference to AB is a note
    point = {"AB": 0.80, "BA": 0.84, "SYM": 0.90, "FUSE": 0.85}
    cis = {("SYM", "AB"): (0.06, 0.14), ("SYM", "BA"): (0.02, 0.10)}
    worse = {("SYM", "AB"): {"p95": (0.3, 1.5), "rate": (-0.05, 0.1)}}
    v = ab.decide(point, zero, _cmp(point, cis, guard=worse), ORDER)
    assert v.winner == "SYM" and v.vetoed == ()
    assert len(v.notes) == 1 and "AB" in v.notes[0]


def test_a_vetoed_most_complex_arm_leaves_the_rule_to_the_rest():
    point = {"AB": 0.80, "BA": 0.82, "SYM": 0.88, "FUSE": 0.94}
    zero = dict.fromkeys(point, 0.0)
    cis = {("FUSE", "AB"): (0.1, 0.2), ("FUSE", "BA"): (0.08, 0.16), ("FUSE", "SYM"): (0.02, 0.1),
           ("SYM", "AB"): (0.04, 0.12), ("SYM", "BA"): (0.02, 0.10)}  # fmt: skip
    assert ab.decide(point, zero, _cmp(point, cis), ORDER).winner == "FUSE"
    worse = {("FUSE", "SYM"): {"p95": (-0.1, 0.4), "rate": (0.02, 0.2)}}  # the share alone
    v = ab.decide(point, zero, _cmp(point, cis, guard=worse), ORDER)
    assert v.winner == "SYM" and v.vetoed == (("FUSE", "SYM"),)


def test_the_order_must_name_every_arm_once():
    point = {"AB": 0.8, "BA": 0.8}
    with pytest.raises(ValueError, match="order"):
        ab.decide(point, dict.fromkeys(point, 0.0), _cmp(point), (("AB",),))


# driver

HELD_COLS = ["stem", "scene", "item", "recipe", "violation", "whole_picture", "area_target",
             "local_area_pct", "median_refpx", "hole_max"]  # fmt: skip
TRIP_COLS = ["pair_id", "scene", "local_area_pct", "median_refpx", "hole_max"]


def _head(root: Path, name: str, seed: int, pos: float, twin: float, tripod: float, **cfg) -> Path:
    """A head folder with both evaluations: 3 scenes x (2 violations, 2 twins, 1 whole-picture
    pair) per domain and 4 tripods in 2 scenes; every violation scores ``pos``, every twin
    ``twin``, every tripod ``tripod``."""
    d = root / name
    for folder in ab.DOMAINS.values():
        held = []
        for s in range(3):
            sc = f"{folder}_scene{s}"
            held += [
                [f"add-{sc}-0", sc, f"{sc}/0", "add_rect", "add", "False", 0.02, pos, 0.3, 0.01],
                [f"move-{sc}-0", sc, f"{sc}/0", "move", "move", "False", 0.05, pos, 0.3, 0.01],
                [f"identity-{sc}-0", sc, f"{sc}/0", "identity", "", "False", "", twin, 0.2, 0.0],
                [f"relight-{sc}-0", sc, f"{sc}/0", "relight", "", "False", "", twin, 0.2, 0.0],
                [f"wp_shift-{sc}-0", sc, f"{sc}/0", "wp_shift", "", "True", "", 99.0, 9.0, 0.0],
            ]
        trip = [[f"t{i}", f"room{i // 2}", tripod, 0.25, 0.0] for i in range(4)]
        (d / folder).mkdir(parents=True)
        for file, cols, rows in (
            ("heldout_scores.csv", HELD_COLS, held),
            ("tripod_scores.csv", TRIP_COLS, trip),
        ):
            with (d / folder / file).open("w", newline="", encoding="utf-8") as fh:
                w = csv.writer(fh)
                w.writerow(cols)
                w.writerows(rows)
    config = {"cache": ["c"], "val_cache": ["v"], "out": name, "steps": 10, "batch": 2,
              "lr": 1e-3, "seed": seed, "head": {"widths": [8, 8], "arm": "SYM"}}  # fmt: skip
    config.update(cfg)
    (d / "config.json").write_text(json.dumps(config), encoding="utf-8")
    return d


@pytest.fixture
def runs(tmp_path, monkeypatch):
    monkeypatch.setenv("GCONBENCH_RUNS_ROOT", str(tmp_path))
    return tmp_path


def _arms(runs, good_tripod=0.0, chance_tripod=0.0):
    return {
        # separates perfectly: violations 5 and 7 (mean 6) above twins 0 and 2 (mean 1)
        "GOOD": [
            _head(runs, "good0", 0, 5, 0, good_tripod),
            _head(runs, "good1", 1, 7, 2, good_tripod),
        ],
        # at chance: every pair scores the same
        "CHANCE": [
            _head(runs, "ch0", 0, 1, 1, chance_tripod),
            _head(runs, "ch1", 1, 1, 1, chance_tripod),
        ],
    }


def test_the_driver_writes_the_tables_runs_the_module_and_decides(runs):
    out = runs / "read"
    rep = ab.compare(_arms(runs), (("CHANCE",), ("GOOD",)), out, n_draws=50)
    good, chance = rep["arms"]["GOOD"], rep["arms"]["CHANCE"]
    assert good["deciding"] == 1.0 and chance["deciding"] == 0.5
    assert good["domain"] == {"multilum": 1.0, "hypersim": 1.0}
    assert good["per_seed"] == [1.0, 1.0] and good["seed_range"] == 0.0
    assert rep["verdict"]["winner"] == "GOOD" and list(rep["verdict"]["beats"]) == [
        ("GOOD", "CHANCE")
    ]
    assert rep["counts"]["multilum"] == {"violations": 6, "twins": 6, "scenes": 3}
    assert rep["counts"]["tripods"] == 4 and rep["counts"]["tripod_scenes"] == 2

    for dom in ab.DOMAINS:
        with (out / dom / "scores.csv").open(newline="", encoding="utf-8") as fh:
            scores = {r["pair_id"]: r for r in csv.DictReader(fh)}
        with (out / dom / "answers.csv").open(newline="", encoding="utf-8") as fh:
            answers = {r["pair_id"]: r for r in csv.DictReader(fh)}
        folder = ab.DOMAINS[dom]
        add = f"add-{folder}_scene0-0"
        # seed-averaged per pair, the single seeds beside it; the whole-picture pair is out
        assert float(scores[add]["GOOD"]) == 6.0 and float(scores[add]["GOOD_s1"]) == 7.0
        assert len(scores) == len(answers) == 12 + 4
        assert not any(k.startswith("wp_shift") for k in scores)
        assert answers[add] == {"pair_id": add, "type": "add", "size_bin": "0.02", "violated": "1"}
        twin = answers[f"relight-{folder}_scene0-0"]
        assert (twin["type"], twin["size_bin"], twin["violated"]) == ("twin", "relight", "0")
        assert answers["tripod/t0"]["type"] == "tripod"
        # the evaluation module ran with the fixed false-alarm rate, AUROC against the twins
        with (out / dom / "report.csv").open(newline="", encoding="utf-8") as fh:
            report = list(csv.DictReader(fh))
        fa = [r for r in report if r["stat"] == "target_fa"]
        assert len(fa) == 1 and float(fa[0]["value"]) == ab.FA
        au = [r for r in report if r["subset"] == "all vs twin" and r["readout"] == "GOOD"]
        assert len(au) == 1 and float(au[0]["value"]) == 1.0
        assert any(r["subset"] == "type=move vs twin" for r in report)

    text = ab.as_text("toy", rep)
    assert "Verdict: GOOD (decided)" in text and "GOOD beats CHANCE" in text
    assert "read/multilum/scores.csv" in text and "good0" in text  # every number names its file


def test_the_guard_of_the_driver_is_read_on_the_tripods(runs):
    # the perfect arm flags every tripod (area 2 % against 0): as the more complex arm it
    # does not displace the simpler one
    rep = ab.compare(_arms(runs, good_tripod=2.0), (("CHANCE",), ("GOOD",)), runs / "r", n_draws=50)
    assert rep["arms"]["GOOD"]["guard"] == {"p95": 2.0, "rate": 1.0}
    assert rep["arms"]["CHANCE"]["guard"] == {"p95": 0.0, "rate": 0.0}
    assert rep["verdict"]["winner"] == "CHANCE"
    assert [tuple(v) for v in rep["verdict"]["vetoed"]] == [("GOOD", "CHANCE")]
    assert "guard" in ab.as_text("toy", rep).split("Verdict:")[1]


def _noisy(d: Path, salt: int) -> Path:
    """Replace the scores of a head by pseudo-random ones that depend on the pair only."""
    for folder in ab.DOMAINS.values():
        f = d / folder / "heldout_scores.csv"
        with f.open(newline="", encoding="utf-8") as fh:
            rows = list(csv.DictReader(fh))
        rng = np.random.default_rng(salt)
        for r in rows:
            r["local_area_pct"] = float(rng.integers(0, 4)) + (2.0 if r["violation"] else 0.0)
        with f.open("w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=HELD_COLS)
            w.writeheader()
            w.writerows(rows)
    return d


def test_the_bootstrap_is_paired_over_the_arms(runs):
    """Two arms with the same scores on every pair differ by exactly 0 on every draw.
    Draws that were not shared between the arms would give an interval with a width."""
    arms = {
        "ONE": [_noisy(_head(runs, "one0", 0, 0, 0, 0.0), 7), _noisy(_head(runs, "one1", 1, 0, 0, 0.0), 8)],
        "SAME": [_noisy(_head(runs, "same0", 0, 0, 0, 0.0), 7), _noisy(_head(runs, "same1", 1, 0, 0, 0.0), 8)],
    }  # fmt: skip
    rep = ab.compare(arms, (("ONE",), ("SAME",)), runs / "r", n_draws=200)
    one = rep["arms"]["ONE"]
    assert 0.5 < one["deciding"] < 1.0  # the scores do overlap, the draws do vary
    assert one["deciding_ci"][1] - one["deciding_ci"][0] > 0.01
    c = next(k for k in rep["comparisons"] if (k["x"], k["y"]) == ("SAME", "ONE"))
    assert c["diff"] == 0.0 and tuple(c["ci"]) == (0.0, 0.0)
    assert all(tuple(v) == (0.0, 0.0) for v in c["domain_ci"].values())


def test_tripods_of_the_two_evaluations_may_differ_by_a_few_cells_only(runs):
    """A head scores the tripods in both of its evaluations. The reader takes the first
    (multilum) and accepts a difference of a few cells from two GPU processes, records
    it, and refuses a real disagreement."""
    arms = _arms(runs)

    def shift(delta):
        f = arms["GOOD"][0] / "eval" / "tripod_scores.csv"
        with f.open(newline="", encoding="utf-8") as fh:
            rows = list(csv.DictReader(fh))
        rows[0]["local_area_pct"] = float(rows[0]["local_area_pct"]) + delta
        with f.open("w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=TRIP_COLS)
            w.writeheader()
            w.writerows(rows)

    shift(0.002)
    rep = ab.compare(arms, (("CHANCE",), ("GOOD",)), runs / "r", n_draws=5)
    assert rep["tripod_max_abs_diff"] == pytest.approx(0.002)
    assert rep["arms"]["GOOD"]["guard"] == {"p95": 0.0, "rate": 0.0}  # the multilum file
    shift(0.5)
    with pytest.raises(ValueError, match="tripods"):
        ab.compare(arms, (("CHANCE",), ("GOOD",)), runs / "r2", n_draws=5)


def test_heads_of_different_recipes_or_pairs_are_refused(runs):
    arms = _arms(runs)
    arms["CHANCE"][1] = _head(runs, "other_steps", 1, 1, 1, 0.0, steps=20)
    with pytest.raises(ValueError, match="steps"):
        ab.compare(arms, (("CHANCE",), ("GOOD",)), runs / "r1", n_draws=5)

    arms = _arms(runs / "b")
    arms["CHANCE"][1] = _head(runs / "b", "other_seed", 5, 1, 1, 0.0)
    with pytest.raises(ValueError, match="seeds"):
        ab.compare(arms, (("CHANCE",), ("GOOD",)), runs / "r2", n_draws=5)

    arms = _arms(runs / "c")
    f = arms["GOOD"][0] / "eval" / "heldout_scores.csv"
    lines = f.read_text(encoding="utf-8").splitlines()
    f.write_text("\n".join(lines[:-2]) + "\n", encoding="utf-8")  # a partial evaluation
    with pytest.raises(ValueError, match="other pairs"):
        ab.compare(arms, (("CHANCE",), ("GOOD",)), runs / "r3", n_draws=5)


def test_arm_and_kind_may_differ_between_the_heads_of_a_comparison(runs):
    arms = _arms(runs)
    for d in arms["GOOD"]:
        cfg = json.loads((d / "config.json").read_text(encoding="utf-8"))
        cfg["head"].update(arm="FUSE", kind="unet_attn")
        cfg["without"] = None
        (d / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
    rep = ab.compare(arms, (("CHANCE",), ("GOOD",)), runs / "r", n_draws=5)
    assert rep["recipe"]["steps"] == 10 and rep["recipe"]["seeds"] == [0, 1]


def test_cli_writes_the_verdict_and_names_it(runs, capsys):
    _arms(runs)
    code = ab.main(
        ["--name", "toy", "--arm", "GOOD=good0,good1", "--arm", "CHANCE=ch0,ch1",
         "--order", "CHANCE", "GOOD", "--out", "read", "--draws", "20",
         "--min-seeds", "2", "--labels", "none"]
    )  # fmt: skip
    assert code == 0
    assert "Verdict: GOOD (decided)" in (runs / "read" / "verdict.txt").read_text(encoding="utf-8")
    assert json.loads((runs / "read" / "verdict.json").read_text(encoding="utf-8"))["draws"] == 20


# leave one type out


def _without(d: Path, types) -> Path:
    cfg = json.loads((d / "config.json").read_text(encoding="utf-8"))
    cfg["without"] = types
    cfg["head"]["kind"] = "unet_attn"  # legacy heads have no kind field
    (d / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
    return d


def _set_scores(d: Path, violation: str, value: float) -> None:
    for folder in ab.DOMAINS.values():
        f = d / folder / "heldout_scores.csv"
        with f.open(newline="", encoding="utf-8") as fh:
            rows = list(csv.DictReader(fh))
        for r in rows:
            if r["violation"] == violation:
                r["local_area_pct"] = value
        with f.open("w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=HELD_COLS)
            w.writeheader()
            w.writerows(rows)


def test_leave_one_type_out_reads_the_held_out_type_against_the_twins(runs):
    """The full head separates every violation (5 against twins at 1). The head trained
    without move scores moved pairs like twins (1): AUROC 0.5 on moves, the full head 1.0.
    Its pastes are not part of the row. The median readout (0.3 against 0.2) gives 1.0."""
    full = _head(runs, "full", 0, 5, 1, 0.0)
    no_move = _without(_head(runs, "no_move", 0, 5, 1, 0.0), ["move"])
    _set_scores(no_move, "move", 1)
    rep = ab.leave_one_out(full, {"move": no_move}, runs / "loto", n_draws=20)
    got = [(r["type"], r["domain"]) for r in rep["rows"]]
    assert got == [("move", "multilum"), ("move", "hypersim")]
    for r in rep["rows"]:
        assert (r["n_pos"], r["n_neg"]) == (3, 6)
        assert (r["without"], r["full"], r["median"]) == (0.5, 1.0, 1.0)
        assert r["diff"] == -0.5 and r["ci"] == (-0.5, -0.5)
    text = (runs / "loto" / "leave_one_out.txt").read_text(encoding="utf-8")
    assert "no_move" in text and "without - full" in text
    # a type with no pair in the evaluations has no row
    no_bend = _without(_head(runs, "no_bend", 0, 5, 1, 0.0), ["bend"])
    assert ab.leave_one_out(full, {"bend": no_bend}, runs / "l2", 5)["rows"] == []


def test_leave_one_type_out_refuses_the_wrong_heads(runs):
    full = _head(runs, "full", 0, 5, 1, 0.0)
    with pytest.raises(ValueError, match="not without"):
        ab.leave_one_out(full, {"move": _head(runs, "plain", 0, 5, 1, 0.0)}, runs / "a", 5)
    other = _without(_head(runs, "s1", 1, 5, 1, 0.0), ["move"])
    with pytest.raises(ValueError, match="seed"):
        ab.leave_one_out(full, {"move": other}, runs / "b", 5)
    with pytest.raises(ValueError, match="not a full head"):
        ab.leave_one_out(other, {"move": other}, runs / "c", 5)


def test_cli_leave_one_type_out(runs, capsys):
    _head(runs, "full", 0, 5, 1, 0.0)
    _without(_head(runs, "no_add", 0, 5, 1, 0.0), ["add"])
    args = ["--full", "full", "--without", "add=no_add", "--out", "loto", "--draws", "5"]
    assert ab.main(args) == 0
    assert "add" in capsys.readouterr().out and (runs / "loto" / "leave_one_out.json").is_file()


# what the numbers of the rule are made of
# (audit of 2026-11-16: one-clause changes of the reader that the tests above let pass)


def test_the_seed_range_of_either_arm_counts_and_a_difference_equal_to_it_is_no_tie():
    order = (("LOW",), ("HIGH",))
    point = {"LOW": 0.5, "HIGH": 0.75}
    cis = {("HIGH", "LOW"): (0.1, 0.4)}
    # the leading arm is the noisy one: its range 0.3 is above the difference 0.25
    v = ab.decide(point, {"LOW": 0.0, "HIGH": 0.3}, _cmp(point, cis), order)
    assert v.winner == "LOW" and "seed range" in v.readings["HIGH vs LOW"]
    v = ab.decide(point, {"LOW": 0.3, "HIGH": 0.0}, _cmp(point, cis), order)
    assert v.winner == "LOW"
    # "smaller than the seed range" is a tie; equal to it is not smaller
    v = ab.decide(point, {"LOW": 0.25, "HIGH": 0.25}, _cmp(point, cis), order)
    assert v.winner == "HIGH" and v.beats == (("HIGH", "LOW"),)


def _set(d: Path, folder: str, pos=None, twin=None, tripod=None) -> None:
    """Overwrite the scores of one evaluation folder: ``pos`` and ``twin`` are cycled over
    the violation pairs and the twins in file order, ``tripod`` over the tripods."""
    f = d / folder / "heldout_scores.csv"
    with f.open(newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    i = j = 0
    for r in rows:
        if r["violation"] and pos is not None:
            r["local_area_pct"] = pos[i % len(pos)]
            i += 1
        elif r["recipe"] in ("identity", "relight") and twin is not None:
            r["local_area_pct"] = twin[j % len(twin)]
            j += 1
    with f.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=HELD_COLS)
        w.writeheader()
        w.writerows(rows)
    if tripod is not None:
        f = d / folder / "tripod_scores.csv"
        with f.open(newline="", encoding="utf-8") as fh:
            rows = list(csv.DictReader(fh))
        for k, r in enumerate(rows):
            r["local_area_pct"] = tripod[k % len(tripod)]
        with f.open("w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=TRIP_COLS)
            w.writeheader()
            w.writerows(rows)


def test_the_deciding_number_is_read_on_the_seed_averaged_area(runs):
    """Seed 0 scores the two violations of a scene 3 and 1 against twins 2 and 0, seed 1
    scores them 1 and 3 against 0 and 2: each seed alone has AUROC 3/4 (the 1 loses to
    the 2). Averaged per pair the violations are 2 and 2 against twins 1 and 1: AUROC 1."""
    a0, a1 = _head(runs, "a0", 0, 0, 0, 0.0), _head(runs, "a1", 1, 0, 0, 0.0)
    for folder in ab.DOMAINS.values():
        _set(a0, folder, pos=[3, 1], twin=[2, 0])
        _set(a1, folder, pos=[1, 3], twin=[0, 2])
    rep = ab.compare({"A": [a0, a1]}, (("A",),), runs / "r", n_draws=5)
    assert rep["arms"]["A"]["per_seed"] == [0.75, 0.75]
    assert rep["arms"]["A"]["deciding"] == 1.0


def test_the_deciding_number_is_the_mean_of_both_domains(runs):
    a0, a1 = _head(runs, "a0", 0, 5, 1, 0.0), _head(runs, "a1", 1, 5, 1, 0.0)
    for d in (a0, a1):
        _set(d, ab.DOMAINS["hypersim"], pos=[1], twin=[1])  # at chance on Hypersim only
    rep = ab.compare({"A": [a0, a1]}, (("A",),), runs / "r", n_draws=5)
    assert rep["arms"]["A"]["domain"] == {"multilum": 1.0, "hypersim": 0.5}
    assert rep["arms"]["A"]["deciding"] == 0.75 and rep["arms"]["A"]["per_seed"] == [0.75, 0.75]


def test_the_guard_is_read_on_the_seed_averaged_area(runs):
    """The complex arm flags no tripod with seed 0 and every tripod with seed 1 (area 2 %):
    averaged, every tripod sits at 1 %, above the cut. Read on seed 0 alone the guard
    would be clean and the complex arm would be taken."""
    simple = [_head(runs, "s0", 0, 1, 1, 0.0), _head(runs, "s1", 1, 1, 1, 0.0)]  # at chance
    cplx = [_head(runs, "c0", 0, 5, 1, 0.0), _head(runs, "c1", 1, 5, 1, 0.0)]
    for folder in ab.DOMAINS.values():
        _set(cplx[1], folder, tripod=[2.0])
    rep = ab.compare({"S": simple, "C": cplx}, (("S",), ("C",)), runs / "r", n_draws=50)
    assert rep["arms"]["C"]["guard"] == {"p95": 1.0, "rate": 1.0}
    assert [g["p95"] for g in rep["arms"]["C"]["guard_per_seed"]] == [0.0, 2.0]
    assert rep["arms"]["C"]["deciding"] == 1.0 and rep["arms"]["S"]["deciding"] == 0.5
    assert [tuple(v) for v in rep["verdict"]["vetoed"]] == [("C", "S")]
    assert rep["verdict"]["winner"] == "S"


# what the reader refuses (same audit)


def _labelled(runs, name, seed, arm, kind=None, **cfg):
    head = {"widths": [8, 8], "arm": arm}
    if kind:
        head["kind"] = kind
    return _head(runs, name, seed, 5, 1, 0.0, head=head, **cfg)


def test_an_arm_label_must_be_the_arm_of_its_heads(runs):
    arms = {
        "AB": [_labelled(runs, "ab0", 0, "AB"), _labelled(runs, "ab1", 1, "AB")],
        "BA": [_labelled(runs, "ba0", 0, "BA"), _labelled(runs, "ba1", 1, "BA", kind="unet_attn")],
    }
    order = (("AB", "BA"),)
    assert ab.compare(arms, order, runs / "ok", n_draws=5, labels="arm")["verdict"]["winner"]
    arms["AB"][1] = _labelled(runs, "wrong", 1, "BA")  # a BA head listed under AB
    with pytest.raises(ValueError, match="listed under 'AB'"):
        ab.compare(arms, order, runs / "r1", n_draws=5, labels="arm")
    arms["AB"][1] = _labelled(runs, "plain", 1, "AB", kind="unet_plain")  # another kind
    with pytest.raises(ValueError, match="one kind"):
        ab.compare(arms, order, runs / "r2", n_draws=5, labels="arm")


def test_a_kind_label_must_be_the_kind_of_its_heads_and_the_arm_shared(runs):
    def arms(default_arm):
        return {
            # legacy heads carry no kind: the default kind
            "unet_attn": [_labelled(runs, f"d0{default_arm}", 0, default_arm), _labelled(runs, f"d1{default_arm}", 1, default_arm)],
            "hier_tf": [_labelled(runs, f"h0{default_arm}", 0, "SYM", "hier_tf"), _labelled(runs, f"h1{default_arm}", 1, "SYM", "hier_tf")],
        }  # fmt: skip

    order = (("unet_attn",), ("hier_tf",))
    assert ab.compare(arms("SYM"), order, runs / "ok", n_draws=5, labels="kind")["verdict"][
        "winner"
    ]
    with pytest.raises(ValueError, match="one arm"):  # the default heads are another arm
        ab.compare(arms("FUSE"), order, runs / "r1", n_draws=5, labels="kind")


def test_cli_checks_labels_and_wants_three_seeds(runs):
    for k in range(3):
        _labelled(runs, f"ab{k}", k, "AB")
        _labelled(runs, f"ba{k}", k, "BA")
    base = ["--name", "toy", "--order", "AB,BA", "--out", "read", "--draws", "5"]
    assert ab.main([*base, "--arm", "AB=ab0,ab1,ab2", "--arm", "BA=ba0,ba1,ba2"]) == 0
    with pytest.raises(SystemExit):  # two seeds
        ab.main([*base, "--arm", "AB=ab0,ab1", "--arm", "BA=ba0,ba1"])
    with pytest.raises(ValueError, match="listed under"):  # the folders swapped
        ab.main([*base, "--arm", "AB=ba0,ba1,ba2", "--arm", "BA=ab0,ab1,ab2"])
    with pytest.raises(SystemExit):  # labels that are neither arms nor kinds
        ab.main([*base[:2], "--order", "X,Y", "--out", "r", "--arm", "X=ab0,ab1,ab2", "--arm", "Y=ba0,ba1,ba2"])  # fmt: skip


def test_heads_trained_on_another_device_are_another_recipe(runs):
    arms = _arms(runs)
    arms["CHANCE"][1] = _head(runs, "cpu_head", 1, 1, 1, 0.0, device="cpu")
    with pytest.raises(ValueError, match="device"):
        ab.compare(arms, (("CHANCE",), ("GOOD",)), runs / "r", n_draws=5)


def test_a_scored_test_slice_scene_stops_the_reader(runs, tmp_path):
    arms = _arms(runs)
    order = (("CHANCE",), ("GOOD",))

    def listed(name, dataset, scene, reason):  # one file per case: the list is cached by path
        entry = {"scene": scene, "reason": reason, "date": "2026-10-14"}
        path = tmp_path / f"{name}.json"
        path.write_text(json.dumps({dataset: [entry]}), encoding="utf-8")
        return path

    tripod = listed("a", "multilum", "room0", "Test slice toy of the shared split.")
    with pytest.raises(ValueError, match="test-slice"):
        ab.compare(arms, order, runs / "r1", n_draws=5, exclusions=tripod)
    held = listed("b", "hypersim", "eval_scene1", "Test slice toy of the shared split.")
    with pytest.raises(ValueError, match="test-slice"):
        ab.compare(arms, order, runs / "r2", n_draws=5, exclusions=held)
    # an audit exclusion (a scene with bad matcher labels) is no test slice
    audit = listed("c", "hypersim", "eval_scene1", "Camera convention check failed.")
    rep = ab.compare(arms, order, runs / "r3", n_draws=5, exclusions=audit)
    assert rep["test_slice_check"] == {"multilum": 3, "hypersim": 3, "tripods": 2}


def test_the_violations_against_the_tripods_are_reported_beside(runs):
    out = runs / "read"
    ab.compare(_arms(runs), (("CHANCE",), ("GOOD",)), out, n_draws=5)
    for dom in ab.DOMAINS:
        with (out / dom / "report_tripods.csv").open(newline="", encoding="utf-8") as fh:
            rows = list(csv.DictReader(fh))
        au = [
            r
            for r in rows
            if r["subset"] == "all" and r["stat"] == "auroc" and r["readout"] == "GOOD"
        ]
        assert len(au) == 1 and int(au[0]["n_neg"]) == 4  # the four tripods
