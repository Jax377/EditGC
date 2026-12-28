"""The scorer evaluation on hand-made tables whose every number is worked out by hand."""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path

import numpy as np
import pytest

from gconbench.scorer import evaluation as ev
from gconbench.scorer.evaluation import auroc, matched_cut, rate_at


def test_auroc_perfect_inverted_and_ties():
    assert auroc([3, 4, 5], [0, 1, 2]) == 1.0
    assert auroc([0, 1], [2, 3]) == 0.0
    assert auroc([1, 1], [1, 1]) == 0.5
    # 2 x 2 pairs: (2>1) win, (2 vs 2) tie, (3>1) win, (3>2) win -> 3.5 / 4
    assert auroc([2, 3], [1, 2]) == pytest.approx(3.5 / 4)


def test_auroc_ranks_a_pair_without_a_value_above_every_value_and_needs_both_classes():
    # A pair without a value stays in and counts as larger
    # than every value; the drop gave 0.0, 1.0 and nan on the first three lines
    assert auroc([0.0, math.nan], [1.0]) == 0.5  # the positive without a value wins
    assert auroc([1.0, 2.0], [0.0, math.nan]) == 0.5  # the negative without a value wins
    assert auroc([math.nan], [math.nan]) == 0.5  # two pairs without a value tie
    # (1 > 0) win, (1 vs none) loss, (none > 0) win, (none vs none) tie -> 2.5 / 4
    assert auroc([1.0, math.nan], [0.0, math.nan]) == pytest.approx(2.5 / 4)
    assert auroc([math.nan, math.nan], [5.0, 7.0]) == 1.0
    assert auroc([5.0, 7.0], [math.nan, math.nan]) == 0.0
    assert math.isnan(auroc([], [0.0]))
    assert math.isnan(auroc([0.0], []))


def test_rate_at_counts_at_or_above_and_a_pair_without_a_value_as_above():
    assert rate_at([0.0, 0.5, 0.6, 1.0], 0.5) == 0.75
    assert rate_at([math.nan, 1.0, 0.0, 0.0], 0.5) == 0.5  # the drop gave 1 of 3
    assert rate_at([math.nan], 1e300) == 1.0
    assert math.isnan(rate_at([], 0.5))


def test_a_rate_at_a_cut_without_a_value_has_no_value_never_zero():
    assert math.isnan(rate_at([0.0, 1.0], math.nan))
    assert math.isnan(rate_at([math.nan, 1.0], math.nan))


def test_matched_cut_counts_a_negative_without_a_value_as_a_false_alarm():
    neg = [*map(float, range(18)), math.nan, math.nan]  # 20 negatives, two without a value
    # budget 3 of 20: the two without a value and one more, so the cut is the largest value
    # (the drop gave 16: two of the 18 with a value)
    c = matched_cut(neg, 0.15)
    assert c == 17.0 and rate_at(neg, c) == pytest.approx(0.15)
    # budget 2 of 20: used up by the two without a value, the cut lies above every value
    c = matched_cut(neg, 0.10)
    assert c == np.nextafter(17.0, np.inf) and rate_at(neg, c) == pytest.approx(0.10)


def test_matched_cut_has_no_value_when_the_pairs_without_a_value_exceed_the_budget():
    neg = [*map(float, range(18)), math.nan, math.nan]
    c = matched_cut(neg, 0.05)  # two of 20 without a value: 10 % > 5 %
    assert isinstance(c, float) and math.isnan(c)
    assert math.isnan(rate_at(neg, c)) and math.isnan(rate_at([100.0], c))
    assert math.isnan(matched_cut([math.nan, math.nan], 0.5))  # no negative has a value
    assert math.isnan(matched_cut([], 0.5))


def test_matched_cut_without_a_budget_has_no_value():
    # no budget, no cut: not a cut just above the largest value
    c = matched_cut([0.0, 0.5, 1.0], math.nan)
    assert isinstance(c, float) and math.isnan(c)
    assert math.isnan(matched_cut([0.0, 0.5, math.nan], math.nan))
    assert math.isnan(matched_cut(np.array([3.0]), float("nan")))


def test_matched_cut_is_unchanged_when_every_negative_has_a_value():
    neg = np.array([0.3, 0.1, 0.1, 0.7, 0.2, 0.9, 0.4, 0.4, 0.4, 0.0])
    for fa in (0.0, 0.05, 0.1, 0.2, 0.25, 0.3, 0.5, 0.9, 1.0):
        c = matched_cut(neg, fa)
        assert (neg >= c).mean() <= fa + 1e-12
        below = neg[neg < c]
        if len(below):  # the next smaller cut would exceed the budget
            assert (neg >= below.max()).mean() > fa + 1e-12


def test_matched_cut_is_the_smallest_cut_within_the_false_alarm_budget():
    neg = np.array([0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9])
    c = matched_cut(neg, 0.2)
    assert c == 0.8 and rate_at(neg, c) == pytest.approx(0.2)
    c0 = matched_cut(neg, 0.0)  # zero budget: anything above the largest negative
    assert c0 == np.nextafter(0.9, np.inf) and rate_at(neg, c0) == 0.0
    assert rate_at([0.95, 0.9], c0) == 0.5
    # ties at the boundary cannot be split: the budget is never exceeded
    assert rate_at([1, 1, 1, 0], matched_cut([1, 1, 1, 0], 0.5)) == 0.0


# known answers

READOUTS = ("scorer", "median")


def _csv(path: Path, header: list[str], rows: list[list]) -> Path:
    with path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(header)
        w.writerows(rows)
    return path


def _scores(tmp_path: Path, blank: tuple[tuple[str, str], ...] = ()) -> Path:
    """``blank``: (pair id, readout) cells written empty, a pair without that value."""
    rows = [
        # tripods: at FA 0.25 the scorer's cut is 1 (one of four >= 1), the median's 0.4
        ["t1", 0, 0.1],
        ["t2", 0, 0.2],
        ["t3", 0, 0.3],
        ["t4", 1, 0.4],
        # known violations
        ["a1", 2, 0.05],
        ["a2", 3, 0.5],
        ["a3", 5, 0.35],
        ["m1", 0.5, 1.0],
        # another preserved population
        ["r1", 1.5, 0.0],
        # with-minus-without: w is base b plus a violation
        ["w", 1.5, 0.9],
        ["b", 1.0, 0.4],
        # audited edits
        ["P1", 0, 0.5],
        ["P2", 2, 0.1],
        ["P3", 0.5, 0.9],
        ["P4", 9, 0.0],
        ["P5", 3, 0.6],
    ]
    for pid, rd in blank:
        row = next(r for r in rows if r[0] == pid)
        row[1 + READOUTS.index(rd)] = ""
    return _csv(tmp_path / "scores.csv", ["pair_id", *READOUTS], rows)


def _answers(tmp_path: Path, extra: list[list] | None = None) -> Path:
    rows = [
        ["t1", "tripod", "", 0, ""],
        ["t2", "tripod", "", 0, ""],
        ["t3", "tripod", "", 0, ""],
        ["t4", "tripod", "", 0, ""],
        ["a1", "add", "small", 1, ""],
        ["a2", "add", "small", 1, ""],
        ["a3", "add", "large", 1, ""],
        ["m1", "move", "small", 1, ""],
        ["r1", "relight", "", 0, ""],
        *(extra or []),
    ]
    header = ["pair_id", "type", "size_bin", "violated", "base_pair_id"]
    return _csv(tmp_path / "answers.csv", header, rows)


def _get(rows, section, subset, readout, stat):
    key = (section, subset, readout, stat)
    hit = [r for r in rows if (r.section, r.subset, r.readout, r.stat) == key]
    assert len(hit) == 1, (key, len(hit))
    return hit[0]


def _known(tmp_path: Path, extra=None, blank=(), **kw):
    return ev.evaluate(
        ev.read_scores(_scores(tmp_path, blank)),
        answers=ev.read_answers(_answers(tmp_path, extra)),
        readouts=READOUTS,
        **kw,
    )


def test_known_answer_auroc_per_type_and_size_against_the_tripods(tmp_path):
    rows = _known(tmp_path, target_fa=0.25)
    # add/small: scorer [2, 3] above every tripod; median [.05, .5] vs [.1 .2 .3 .4] = 4/8
    assert _get(rows, "known_answer", "type=add size=small", "scorer", "auroc").value == 1.0
    assert _get(rows, "known_answer", "type=add size=small", "median", "auroc").value == 0.5
    # add pooled over sizes: median [.05, .5, .35] -> (0 + 4 + 3) / 12
    assert _get(rows, "known_answer", "type=add", "median", "auroc").value == pytest.approx(7 / 12)
    # move/small: scorer 0.5 beats three of four tripods
    assert _get(rows, "known_answer", "type=move size=small", "scorer", "auroc").value == 0.75
    # all violations: scorer (4+4+4+3)/16, median (0+4+3+4)/16
    r = _get(rows, "known_answer", "all", "scorer", "auroc")
    assert r.value == pytest.approx(15 / 16) and (r.n, r.n_neg) == (4, 4)
    assert _get(rows, "known_answer", "all", "median", "auroc").value == pytest.approx(11 / 16)


def test_hit_rates_at_the_matched_false_alarm_cut(tmp_path):
    rows = _known(tmp_path, target_fa=0.25)
    assert _get(rows, "false_alarm", "tripod", "scorer", "cut").value == 1.0
    assert _get(rows, "false_alarm", "tripod", "median", "cut").value == 0.4
    for rd in READOUTS:
        assert _get(rows, "false_alarm", "tripod", rd, "fa_rate").value == 0.25
    # scorer hits a1 a2 a3, misses m1 (0.5 < 1); median hits a2 and m1
    r = _get(rows, "known_answer", "all", "scorer", "hit_rate")
    assert (r.value, r.k, r.n) == (0.75, 3, 4)
    assert _get(rows, "known_answer", "all", "median", "hit_rate").value == 0.5
    assert _get(rows, "known_answer", "type=add size=large", "median", "hit_rate").value == 0.0
    # the other preserved population at the same cuts: relight 1.5 >= 1, 0.0 < 0.4
    assert _get(rows, "false_alarm", "relight", "scorer", "fa_rate").value == 1.0
    assert _get(rows, "false_alarm", "relight", "median", "fa_rate").value == 0.0


def test_target_false_alarm_rate_from_an_operating_cut(tmp_path):
    rows = _known(tmp_path, fa_from=("scorer", 1.0))  # tripods >= 1: one of four
    assert _get(rows, "false_alarm", "tripod", "-", "target_fa").value == 0.25
    assert _get(rows, "false_alarm", "tripod", "scorer", "operating_cut").value == 1.0
    assert _get(rows, "false_alarm", "tripod", "median", "cut").value == 0.4
    with pytest.raises(ValueError):
        _known(tmp_path, target_fa=0.25, fa_from=("scorer", 1.0))
    with pytest.raises(ValueError):
        _known(tmp_path)


def test_with_minus_without_scores_the_difference_to_the_base(tmp_path):
    rows = _known(tmp_path, [["w", "paste", "small", 1, "b"]], target_fa=0.25)
    # scorer 1.5 - 1.0 = 0.5 < cut 1 (the raw 1.5 would hit); median 0.9 - 0.4 = 0.5 >= 0.4
    assert _get(rows, "known_answer", "type=paste", "scorer", "hit_rate").value == 0.0
    assert _get(rows, "known_answer", "type=paste", "median", "hit_rate").value == 1.0
    rows = _known(tmp_path, [["b", "paste", "small", 1, "w"]], target_fa=0.25)
    assert _get(rows, "known_answer", "type=paste", "scorer", "auroc").value == 0.0


# pairs without a value
#
# The rule of 2026-11-22: a statistic runs over ALL pairs of its population; a pair without
# a value counts as larger than every value; the count stands beside the statistic, also
# when it is 0; the statistic over the pairs with a value is kept as a diagnostic.


def test_a_violation_without_a_value_is_a_hit_and_ranks_above_every_tripod(tmp_path):
    rows = _known(tmp_path, blank=[("a1", "median")], target_fa=0.25)
    # median cut 0.4 as before (every tripod has a value); a1 was a miss at 0.05
    r = _get(rows, "known_answer", "all", "median", "hit_rate")
    assert (r.value, r.k, r.n, r.n_no_value) == (0.75, 3, 4, 1)
    assert r.value_valued == pytest.approx(2 / 3)  # a2 and m1 of a2 a3 m1
    # a1 now beats all four tripods: (4 + 4 + 3 + 4) / 16; over the pairs with a value 11 / 12
    r = _get(rows, "known_answer", "all", "median", "auroc")
    assert r.value == pytest.approx(15 / 16) and r.value_valued == pytest.approx(11 / 12)
    assert (r.n, r.n_neg, r.n_no_value, r.n_neg_no_value) == (4, 4, 1, 0)
    # the other readout has every value: nothing moves, the counts read 0
    r = _get(rows, "known_answer", "all", "scorer", "auroc")
    assert r.value == r.value_valued == pytest.approx(15 / 16)
    assert (r.n, r.n_neg, r.n_no_value, r.n_neg_no_value) == (4, 4, 0, 0)


def test_a_tripod_without_a_value_is_a_false_alarm_and_ranks_above_every_violation(tmp_path):
    rows = _known(tmp_path, blank=[("t1", "median")], target_fa=0.5)
    # budget two of four: t1 (no value) and 0.4, so the cut is 0.4 and the rate 2 / 4
    r = _get(rows, "false_alarm", "tripod", "median", "cut")
    assert (r.value, r.n_no_value, r.value_valued) == (0.4, 1, 0.4)
    r = _get(rows, "false_alarm", "tripod", "median", "fa_rate")
    assert (r.value, r.k, r.n, r.n_no_value) == (0.5, 2, 4, 1)
    assert r.value_valued == pytest.approx(1 / 3)  # 0.4 of 0.2 0.3 0.4
    # every violation loses to t1; against 0.2 0.3 0.4: 0 + 3 + 2 + 3 of 16
    r = _get(rows, "known_answer", "all", "median", "auroc")
    assert r.value == pytest.approx(8 / 16) and r.value_valued == pytest.approx(8 / 12)
    assert (r.n, r.n_neg, r.n_no_value, r.n_neg_no_value) == (4, 4, 0, 1)


def test_a_violation_and_a_tripod_without_a_value_tie(tmp_path):
    rows = _known(tmp_path, blank=[("a1", "median"), ("t1", "median")], target_fa=0.5)
    # a1: tie with t1, beats three (3.5); a2 0.5: 3; a3 0.35: 2; m1 1.0: 3 -> 11.5 / 16
    r = _get(rows, "known_answer", "all", "median", "auroc")
    assert r.value == pytest.approx(11.5 / 16)
    assert (r.n, r.n_neg, r.n_no_value, r.n_neg_no_value) == (4, 4, 1, 1)
    assert r.value_valued == pytest.approx(8 / 9)  # [.5 .35 1.0] against [.2 .3 .4]


def test_a_cut_without_a_value_gives_rates_without_a_value_never_zero(tmp_path):
    blank = [("t1", "median"), ("t2", "median")]
    rows = _known(tmp_path, blank=blank, target_fa=0.25)  # two of four: over the budget
    r = _get(rows, "false_alarm", "tripod", "median", "cut")
    assert math.isnan(r.value) and r.n_no_value == 2
    # the diagnostic keeps the cut over the two tripods with a value (0.3 and 0.4)
    assert r.value_valued == np.nextafter(0.4, np.inf)
    for section, subset, stat in (
        ("false_alarm", "tripod", "fa_rate"),
        ("false_alarm", "relight", "fa_rate"),
        ("known_answer", "all", "hit_rate"),
        ("known_answer", "type=add size=small", "hit_rate"),
    ):
        r = _get(rows, section, subset, "median", stat)
        assert math.isnan(r.value) and r.k is None, (subset, stat)
    r = _get(rows, "false_alarm", "tripod", "median", "fa_rate")
    assert (r.n, r.n_no_value, r.value_valued) == (4, 2, 0.0)
    r = _get(rows, "known_answer", "all", "median", "hit_rate")
    assert (r.n, r.n_no_value, r.value_valued) == (4, 0, 0.5)  # a2 and m1 above 0.4
    # the readout with every value is read as before
    assert _get(rows, "false_alarm", "tripod", "scorer", "cut").value == 1.0
    assert _get(rows, "known_answer", "all", "scorer", "hit_rate").value == 0.75
    # and the files say "no value", not 0
    ev.write_csv(tmp_path / "report.csv", rows)
    with (tmp_path / "report.csv").open(newline="", encoding="utf-8") as fh:
        cells = {(c["subset"], c["readout"], c["stat"]): c for c in csv.DictReader(fh)}
    c = cells[("all", "median", "hit_rate")]
    assert (c["value"], c["k"], c["n"], c["n_no_value"]) == ("nan", "", "4", "0")
    line = next(
        ln
        for ln in ev.as_text(rows).splitlines()
        if ln.split()[:3] == ["all", "median", "hit_rate"]
    )
    assert " nan " in line and "0/4" not in line


def test_a_difference_with_a_side_without_a_value_counts_as_larger(tmp_path):
    extra = [["w", "paste", "small", 1, "b"], ["P1", "content", "", 0, "b"]]
    # the base b has no median: neither difference has a value
    rows = _known(tmp_path, extra, blank=[("b", "median")], target_fa=0.25)
    r = _get(rows, "known_answer", "type=paste", "median", "hit_rate")
    assert (r.value, r.k, r.n, r.n_no_value) == (1.0, 1, 1, 1)
    assert math.isnan(r.value_valued)  # no pair of the subset has a value
    r = _get(rows, "known_answer", "type=paste", "median", "auroc")
    assert (r.value, r.n_no_value) == (1.0, 1) and math.isnan(r.value_valued)
    # a pair where nothing moved, without a value: a false alarm
    r = _get(rows, "false_alarm", "content", "median", "fa_rate")
    assert (r.value, r.k, r.n, r.n_no_value) == (1.0, 1, 1, 1)
    # the scorer column of the same pairs has both sides: 1.5 - 1.0 = 0.5 < cut 1
    r = _get(rows, "known_answer", "type=paste", "scorer", "hit_rate")
    assert (r.value, r.n_no_value) == (0.0, 0)
    # the other side missing counts the same
    rows = _known(tmp_path, extra, blank=[("w", "median")], target_fa=0.25)
    r = _get(rows, "known_answer", "type=paste", "median", "hit_rate")
    assert (r.value, r.k, r.n, r.n_no_value) == (1.0, 1, 1, 1)
    r = _get(rows, "false_alarm", "content", "median", "fa_rate")
    assert (r.value, r.k, r.n, r.n_no_value) == (0.0, 0, 1, 0)  # 0.5 - 0.4 has a value, < 0.4


def test_a_difference_with_both_sides_without_a_value_counts_as_larger(tmp_path):
    extra = [["w", "paste", "small", 1, "b"], ["P1", "content", "", 0, "b"]]
    blank = [("w", "median"), ("b", "median"), ("P1", "median")]
    rows = _known(tmp_path, extra, blank=blank, target_fa=0.25)
    r = _get(rows, "known_answer", "type=paste", "median", "hit_rate")
    assert (r.value, r.k, r.n, r.n_no_value) == (1.0, 1, 1, 1)
    r = _get(rows, "known_answer", "type=paste", "median", "auroc")
    assert (r.value, r.n, r.n_neg, r.n_no_value, r.n_neg_no_value) == (1.0, 1, 4, 1, 0)
    r = _get(rows, "false_alarm", "content", "median", "fa_rate")
    assert (r.value, r.k, r.n, r.n_no_value) == (1.0, 1, 1, 1)


def test_no_tripod_of_the_operating_readout_has_a_value_so_the_diagnostic_has_none(tmp_path):
    blank = [(t, "median") for t in ("t1", "t2", "t3", "t4")]
    rows = _known(tmp_path, blank=blank, fa_from=("median", 0.35))
    # by the rule every tripod is a false alarm of the median: the target rate is 1; over
    # the tripods with a value there is none, so the diagnostic has no rate to match at
    r = _get(rows, "false_alarm", "tripod", "-", "target_fa")
    assert (r.value, r.n_no_value) == (1.0, 4) and math.isnan(r.value_valued)
    # the scorer (tripods 0 0 0 1) is matched at the rate 1: the cut is its smallest value.
    # Its diagnostic cut has no value (no budget), and so has every diagnostic rate
    r = _get(rows, "false_alarm", "tripod", "scorer", "cut")
    assert (r.value, r.n_no_value) == (0.0, 0) and math.isnan(r.value_valued)
    for section, subset, stat in (
        ("false_alarm", "tripod", "fa_rate"),
        ("false_alarm", "relight", "fa_rate"),
        ("known_answer", "all", "hit_rate"),
    ):
        r = _get(rows, section, subset, "scorer", stat)
        assert r.value == 1.0 and r.n_no_value == 0, (subset, stat)
        assert math.isnan(r.value_valued), (subset, stat)
    # the median itself is the operating readout: it is read at its own cut of 0.35 in both
    # readings (decision B2 of 2026-11-27; a cut matched on these tripods has no value)
    r = _get(rows, "false_alarm", "tripod", "median", "cut")
    assert (r.value, r.n_no_value, r.value_valued) == (0.35, 4, 0.35)
    r = _get(rows, "false_alarm", "tripod", "median", "fa_rate")  # the target rate again
    assert (r.value, r.k, r.n, r.n_no_value) == (1.0, 4, 4, 4) and math.isnan(r.value_valued)
    r = _get(rows, "known_answer", "all", "median", "hit_rate")  # .5 .35 1.0 of four
    assert (r.value, r.k, r.n, r.value_valued) == (0.75, 3, 4, 0.75)


def test_the_target_rate_from_an_operating_cut_counts_tripods_without_a_value(tmp_path):
    rows = _known(tmp_path, blank=[("t1", "median")], fa_from=("median", 0.35))
    r = _get(rows, "false_alarm", "tripod", "-", "target_fa")
    assert (r.value, r.n_no_value) == (0.5, 1)  # t1 and 0.4 of four
    assert r.value_valued == pytest.approx(1 / 3)
    # the scorer is matched at that rate: its tripods are 0 0 0 1, so the cut is 1
    r = _get(rows, "false_alarm", "tripod", "scorer", "fa_rate")
    assert (r.value, r.k, r.n, r.n_no_value) == (0.25, 1, 4, 0)


def test_every_score_row_carries_the_count_also_when_it_is_zero(tmp_path):
    rows = _audit(tmp_path)
    scored = [r for r in rows if r.section in ("known_answer", "false_alarm", "audit_agreement")]
    for r in scored:
        if r.stat == "target_fa":  # a rate given by hand has no pairs behind it
            assert r.n_no_value is None and r.value_valued is None
            continue
        assert r.n_no_value == 0, r
        assert r.n_neg_no_value == (0 if r.stat == "auroc" else None), r
        assert r.value_valued == pytest.approx(r.value, nan_ok=True), r
    for r in rows:
        if r.readout == "rater":  # no score behind a rater row
            assert (r.n_no_value, r.n_neg_no_value, r.value_valued) == (None, None, None)
    # the new fields stand at the end: the columns of the old report keep their place
    old = ["section", "subset", "readout", "stat", "value", "source", "k", "n", "n_neg"]
    counts = ["n_no_value", "n_neg_no_value", "value_valued"]
    interval = ["lo", "hi", "n_clusters", "boot_no_value"]
    assert list(ev.ROW_FIELDS) == [*old, *counts, *interval]
    line = next(
        ln
        for ln in ev.as_text(rows).splitlines()
        if "type=add size=small" in ln and " scorer " in ln and " auroc " in ln
    )
    assert line.endswith("n=2 vs 4  no_value=0 vs 0  valued=1")


def test_bad_inputs_raise(tmp_path):
    with pytest.raises(ValueError):  # a readout that is not a score column
        ev.evaluate(ev.read_scores(_scores(tmp_path)), readouts=["scorer", "nope"])
    with pytest.raises(ValueError):
        _known(tmp_path, target_fa=1.5)
    with pytest.raises(KeyError):
        _known(tmp_path, [["nope", "add", "small", 1, ""]], target_fa=0.25)
    header = ["pair_id", "type", "size_bin", "violated"]
    ans = _csv(tmp_path / "a2.csv", header, [["a1", "add", "small", 1]])
    with pytest.raises(ValueError):
        ev.evaluate(
            ev.read_scores(_scores(tmp_path)),
            answers=ev.read_answers(ans),
            readouts=READOUTS,
            target_fa=0.25,
        )


# the audit label set

BOX_A = {"x0": 0.1, "y0": 0.1, "x1": 0.3, "y1": 0.3}
BOX_B = {"x0": 0.6, "y0": 0.6, "x1": 0.8, "y1": 0.8}
BOX_C = {"x0": 0.4, "y0": 0.0, "x1": 0.5, "y1": 0.1}
PHANTOM = {"x0": 0.62, "y0": 0.55, "x1": 0.78, "y1": 0.72, "type": "added"}
NONE = {"whole": "unchanged", "boxes": []}


def _lab(whole="unchanged", boxes=(), broken=False):
    return {"whole": whole, "content_changed": False, "broken": broken, "boxes": list(boxes)}


def _box(b, type_, unsure=False, source="drawn"):
    return {**b, "type": type_, "unsure": unsure, "source": source, "edited": True}


def _sug(*boxes):
    return {"whole": "unchanged", "boxes": list(boxes)}


def _edit(item, pid):
    return {
        "item": item,
        "a": "x/a.jpg",
        "b": "x/b.png",
        "suggestion": NONE,
        "hidden": {"kind": "edit", "pair_id": pid},
    }


def _known_item(item, kind, answer, planted=None, suggestion=NONE, true_sug=None):
    h = {"kind": kind, "pair_id": f"k{item}", "answer": answer, "planted": planted}
    if planted:
        h["true_suggestion"] = true_sug
    return {
        "item": item,
        "a": "x/a.jpg",
        "b": "labelset:img/b.png",
        "suggestion": suggestion,
        "hidden": h,
    }


def _label_set(tmp_path: Path) -> Path:
    d = tmp_path / "runs" / "_labels" / "t"
    (d / "img").mkdir(parents=True)
    (d / "img" / "b.png").write_bytes(b"png")
    moved = _sug({**BOX_A, "type": "moved"}, {**BOX_B, "type": "moved"})
    items = [
        *(_edit(f"i000{n}", f"P{n}") for n in range(1, 8)),
        _known_item("i0008", "control", NONE),
        _known_item("i0009", "control", NONE, "phantom", _sug(PHANTOM), NONE),
        _known_item("i0010", "control", NONE, "phantom", _sug(PHANTOM), NONE),
        _known_item("i0011", "constructed", _sug({**BOX_A, "type": "added"})),
        _known_item(
            "i0012", "constructed", moved, "missing", NONE, _sug({**BOX_A, "type": "added"})
        ),
        _known_item(
            "i0013",
            "constructed",
            _sug({**BOX_B, "type": "duplicated"}),
            "wrong_type",
            _sug({**BOX_B, "type": "removed"}),
            _sug({**BOX_B, "type": "added"}),
        ),
        _known_item("i0014", "constructed", _sug({**BOX_A, "type": "removed"})),
        _known_item("i0015", "control", NONE, "phantom", _sug(PHANTOM), NONE),
    ]
    (d / "queue.json").write_text(json.dumps({"set": "t", "items": items}), encoding="utf-8")
    near_a = {"x0": 0.11, "y0": 0.1, "x1": 0.3, "y1": 0.31}
    labels = {
        "i0001": _lab(),  # preserved
        "i0002": _lab(boxes=[_box(BOX_A, "moved")]),  # local
        "i0003": _lab("moved"),  # whole picture only
        "i0004": _lab("unsure", [_box(BOX_A, "moved", unsure=True)]),  # unsure
        "i0005": _lab(boxes=[_box(BOX_B, "reshaped")]),  # under a changing prompt
        "i0006": _lab(broken=True),  # broken: out
        # i0007 unlabelled
        "i0008": _lab(),  # control, right
        "i0009": _lab(boxes=[_box(PHANTOM, "added", source="suggested")]),  # phantom kept
        "i0010": _lab(),  # phantom deleted
        "i0011": _lab(boxes=[_box(near_a, "added")]),  # located, right type
        "i0012": _lab(),  # missing suggestion accepted
        "i0013": _lab(boxes=[_box(BOX_B, "removed", source="suggested")]),  # wrong type kept
        "i0014": _lab(boxes=[_box(BOX_C, "removed")]),  # flagged elsewhere: not located
        "i0015": _lab(boxes=[_box(PHANTOM, "added", unsure=True)]),  # phantom kept, hedged
    }
    with (d / "labels.jsonl").open("w", encoding="utf-8") as fh:
        # an earlier submit of i0001, overwritten below: the latest line per item wins
        fh.write(json.dumps({"item": "i0001", "label": _lab("moved"), "secs": 1.0}) + "\n")
        for k, v in labels.items():
            fh.write(json.dumps({"item": k, "label": v, "secs": 2.0}) + "\n")
    return d


def _manifest(tmp_path: Path) -> Path:
    def row(pid, editor, cat):
        prov = {"provider_id": editor, "preset_name": "p", "preset_category": cat}
        return {"pair_id": pid, "provenance": prov}

    rows = [
        row("P1", "X", "preserving"),
        row("P2", "X", "preserving"),
        row("P3", "Y", "preserving"),
        row("P4", "Y", "preserving"),
        row("P5", "Y", "changing"),
        row("P6", "X", "preserving"),
        row("P7", "X", "preserving"),
    ]
    p = tmp_path / "manifest.jsonl"
    p.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    return p


def _audit(tmp_path: Path, blank=(), **fa):
    d = _label_set(tmp_path)
    return ev.evaluate(
        ev.read_scores(_scores(tmp_path, blank)),
        answers=ev.read_answers(_answers(tmp_path)),
        audit=ev.read_audit(d),
        pairs=ev.read_pairs([_manifest(tmp_path)]),
        readouts=READOUTS,
        **(fa or {"target_fa": 0.25}),
    )


def test_rater_call_any_local_whole():
    sure_box_whole_unsure = _lab("unsure", [_box(BOX_A, "moved")])
    assert ev.rater_call(sure_box_whole_unsure, "any") == "violated"
    assert ev.rater_call(sure_box_whole_unsure, "local") == "violated"
    assert ev.rater_call(sure_box_whole_unsure, "whole") == "unsure"
    content_only = {**_lab(), "content_changed": True}  # content-only change
    assert ev.rater_call(content_only, "any") == "preserved"


def test_rater_hit_and_false_alarm_rate_on_known_answer_items(tmp_path):
    rows = _audit(tmp_path)
    # unplanted: constructed i0011 i0014 both flagged; control i0008 clean
    r = _get(rows, "rater", "unplanted", "rater", "hit_rate")
    assert (r.value, r.k, r.n) == (1.0, 2, 2)
    assert _get(rows, "rater", "unplanted", "rater", "fa_rate").value == 0.0
    # all: constructed hits i0011 i0013 i0014, i0012 missed; controls: i0009 flagged
    r = _get(rows, "rater", "all", "rater", "hit_rate")
    assert (r.k, r.n) == (3, 4)
    r = _get(rows, "rater", "all", "rater", "fa_rate")
    assert (r.k, r.n) == (1, 3)  # i0015 rests on an unsure box only: out, counted
    r = _get(rows, "rater", "all", "rater", "unsure")
    assert (r.k, r.n) == (1, 8)
    # answer boxes located (IoU >= 0.5): i0011 yes, i0012 0 of 2, i0013 yes, i0014 no
    r = _get(rows, "rater", "all", "rater", "box_located")
    assert (r.k, r.n) == (2, 5)
    r = _get(rows, "rater", "all", "rater", "box_type_correct")  # i0011 right, i0013 wrong
    assert (r.k, r.n) == (1, 2)
    r = _get(rows, "rater", "unplanted", "rater", "box_located")
    assert (r.k, r.n) == (1, 2)
    # controls without a content field: no per-content rows (the tables of before)
    assert not [r for r in rows if r.subset.startswith("control")]


def test_controls_per_content_are_reported_beside_all_controls(tmp_path):
    # The
    # agreement on the controls of one appearance change is reported separately beside the
    # whole. The rows exist only when the controls carry their content.
    d = _label_set(tmp_path)
    scores = ev.read_scores(_scores(tmp_path))
    plain = ev.evaluate(scores, readouts=READOUTS, audit=ev.read_audit(d))  # before content
    q = json.loads((d / "queue.json").read_text(encoding="utf-8"))
    content = {"i0008": "recolor", "i0009": "relight", "i0010": "recolor", "i0015": "retexture"}
    for it in q["items"]:
        if it["item"] in content:
            it["hidden"]["content"] = content[it["item"]]
    (d / "queue.json").write_text(json.dumps(q), encoding="utf-8")
    audit = ev.read_audit(d)
    assert {it.content for it in audit.items if it.kind == "control"} == set(content.values())
    rows = ev.evaluate(scores, readouts=READOUTS, audit=audit)
    subsets = list(dict.fromkeys(r.subset for r in rows if r.section == "rater"))
    assert subsets[-4:] == [
        "control",
        "control content=recolor",
        "control content=relight",
        "control content=retexture",
    ]
    # all controls: i0008 and i0010 clean, i0009 flagged, i0015 unsure (out of the rate)
    r = _get(rows, "rater", "control", "rater", "fa_rate")
    assert (r.k, r.n) == (1, 3)
    assert (_get(rows, "rater", "control", "rater", "unsure").k, r.n) == (1, 3)
    r = _get(rows, "rater", "control content=recolor", "rater", "fa_rate")
    assert (r.k, r.n, r.value) == (0, 2, 0.0)
    r = _get(rows, "rater", "control content=relight", "rater", "fa_rate")
    assert (r.k, r.n, r.value) == (1, 1, 1.0)
    r = _get(rows, "rater", "control content=retexture", "rater", "fa_rate")
    assert (r.k, r.n) == (0, 0) and math.isnan(r.value)  # its one control rests on unsure
    assert _get(rows, "rater", "control content=retexture", "rater", "unsure").k == 1
    # every row of before is unchanged and in its place
    assert _text_cells([r for r in rows if not r.subset.startswith("control")]) == _text_cells(
        plain
    )


def test_whole_picture_moves_per_content_are_reported_beside_all_moves(tmp_path):
    # the same note: the whole-picture moves are shown on a content-changed crop too, so the
    # moves of each change are reported beside all moves (added 2026-11-28, before the read)
    d = tmp_path / "runs" / "_labels" / "w"
    (d / "img").mkdir(parents=True)
    (d / "img" / "b.png").write_bytes(b"png")
    move = {"kind": "shift", "size": 2.0, "unit": "px", "refpx": 2.0}
    moved = {"whole": "moved", "boxes": [], "move": move}
    items = [
        _known_item("i0101", "control", NONE),
        _known_item("i0102", "constructed", moved),
        _known_item("i0103", "constructed", moved),
        _known_item("i0104", "constructed", moved),
    ]
    for it, c in zip(items, ("recolor", "recolor", "relight", "recolor"), strict=True):
        it["hidden"]["content"] = c
    (d / "queue.json").write_text(json.dumps({"set": "w", "items": items}), encoding="utf-8")
    labels = {"i0101": _lab(), "i0102": _lab("moved"), "i0103": _lab(), "i0104": _lab("unsure")}
    with (d / "labels.jsonl").open("w", encoding="utf-8") as fh:
        for k, v in labels.items():
            fh.write(json.dumps({"item": k, "label": v, "secs": 2.0}) + "\n")
    rows = ev.evaluate(ev.read_scores(_scores(tmp_path)), readouts=READOUTS, audit=ev.read_audit(d))
    subsets = list(dict.fromkeys(r.subset for r in rows if r.section == "rater"))
    i = subsets.index("whole_moves")  # the detection-limit rows of the moves follow them
    assert subsets[i : i + 3] == [
        "whole_moves",
        "whole_moves content=recolor",
        "whole_moves content=relight",
    ]
    assert subsets.index("control content=recolor") < i
    # all moves: i0102 called moved, i0103 missed, i0104 unsure (out of the rate, counted)
    r = _get(rows, "rater", "whole_moves", "rater", "hit_rate")
    assert (r.k, r.n) == (1, 2)
    assert _get(rows, "rater", "whole_moves", "rater", "unsure").k == 1
    r = _get(rows, "rater", "whole_moves content=recolor", "rater", "hit_rate")
    assert (r.k, r.n, r.value) == (1, 1, 1.0)
    r = _get(rows, "rater", "whole_moves content=relight", "rater", "hit_rate")
    assert (r.k, r.n, r.value) == (0, 1, 0.0)
    # the control split stands beside it, the moves are not among the controls
    assert _get(rows, "rater", "control content=recolor", "rater", "fa_rate").n == 1


def test_anchoring_rate_counts_planted_suggestions_the_rater_kept(tmp_path):
    rows = _audit(tmp_path)
    # i0009 kept, i0010 deleted, i0015 kept but marked unsure: still not rejected
    r = _get(rows, "anchoring", "phantom", "rater", "accepted_rate")
    assert (r.k, r.n) == (2, 3)
    assert _get(rows, "anchoring", "missing", "rater", "accepted_rate").value == 1.0
    assert _get(rows, "anchoring", "wrong_type", "rater", "accepted_rate").value == 1.0
    r = _get(rows, "anchoring", "all", "rater", "accepted_rate")
    assert (r.k, r.n) == (4, 5)


def test_per_editor_geometry_change_under_preserving_prompts(tmp_path):
    rows = _audit(tmp_path)
    # X: P1 preserved, P2 local; P6 broken and P7 unlabelled are out
    r = _get(rows, "editor_change", "X", "rater", "change_rate")
    assert (r.k, r.n) == (1, 2)
    assert _get(rows, "editor_change", "X", "rater", "local_rate").value == 0.5
    assert _get(rows, "editor_change", "X", "rater", "whole_rate").value == 0.0
    # Y: P3 whole-picture move, P4 unsure (out of the rates, counted); P5 is a changing prompt
    r = _get(rows, "editor_change", "Y", "rater", "change_rate")
    assert (r.k, r.n) == (1, 1)
    r = _get(rows, "editor_change", "Y", "rater", "unsure")
    assert (r.k, r.n) == (1, 2)
    assert _get(rows, "editor_change", "Y", "rater", "local_rate").n == 1


def test_agreement_with_the_audit_labels(tmp_path):
    rows = _audit(tmp_path)
    # any: violated P2 P3 P5, preserved P1, P4 unsure is out
    assert _get(rows, "audit_agreement", "any", "scorer", "auroc").value == 1.0
    assert _get(rows, "audit_agreement", "any", "median", "auroc").value == pytest.approx(2 / 3)
    # at the matched cuts (scorer 1, median 0.4) the scorer gets P1 P2 P5 right, P3 wrong
    r = _get(rows, "audit_agreement", "any", "scorer", "accuracy")
    assert (r.value, r.k, r.n) == (0.75, 3, 4)
    # kappa: p_o .75, p_e = .5 * .75 + .5 * .25 = .5 -> .5
    assert _get(rows, "audit_agreement", "any", "scorer", "kappa").value == pytest.approx(0.5)
    # median: p_o .5, p_e = .75 * .75 + .25 * .25 = .625 -> -1/3
    assert _get(rows, "audit_agreement", "any", "median", "kappa").value == pytest.approx(-1 / 3)
    # local: violated P2 P5, preserved P1 P3
    r = _get(rows, "audit_agreement", "local", "scorer", "auroc")
    assert (r.value, r.n, r.n_neg) == (1.0, 2, 2)
    # whole picture: violated P3 only
    assert _get(rows, "audit_agreement", "whole", "median", "auroc").value == 1.0


def test_an_audited_edit_without_a_value_counts_as_at_or_above_the_cut(tmp_path):
    rows = _audit(tmp_path, blank=[("P2", "median")])
    # any: violated P2 P3 P5, preserved P1 (P4 unsure is out). P2 has no median, so it ranks
    # above P1 and counts as called violated at the cut 0.4; with its 0.1 it was a miss
    r = _get(rows, "audit_agreement", "any", "median", "auroc")
    assert (r.value, r.n, r.n_neg, r.n_no_value, r.n_neg_no_value) == (1.0, 3, 1, 1, 0)
    assert r.value_valued == 1.0  # 0.9 and 0.6 against 0.5
    # called violated: P1 (0.5, wrong) P2 (no value, right) P3 P5 (right) -> 3 of 4
    r = _get(rows, "audit_agreement", "any", "median", "accuracy")
    assert (r.value, r.k, r.n, r.n_no_value) == (0.75, 3, 4, 1)
    assert r.value_valued == pytest.approx(2 / 3)  # P1 wrong, P3 P5 right
    # kappa: every pair is called violated, so p_e = p_o = .75 and kappa is 0
    r = _get(rows, "audit_agreement", "any", "median", "kappa")
    assert (r.value, r.n, r.n_no_value) == (0.0, 4, 1)


def test_an_edit_called_preserved_without_a_value_ranks_above_every_violated_edit(tmp_path):
    rows = _audit(tmp_path, blank=[("P1", "median")])
    r = _get(rows, "audit_agreement", "any", "median", "auroc")
    assert (r.value, r.n_no_value, r.n_neg_no_value) == (0.0, 0, 1)
    assert math.isnan(r.value_valued)  # no preserved pair with a value is left
    # the scorer column is whole: as in test_agreement_with_the_audit_labels
    r = _get(rows, "audit_agreement", "any", "scorer", "accuracy")
    assert (r.value, r.k, r.n, r.n_no_value, r.value_valued) == (0.75, 3, 4, 0, 0.75)


def test_audit_agreement_at_a_cut_without_a_value_has_no_value(tmp_path):
    rows = _audit(tmp_path, blank=[("t1", "median"), ("t2", "median")])  # over the budget
    r = _get(rows, "audit_agreement", "any", "median", "accuracy")
    assert math.isnan(r.value) and (r.k, r.n, r.n_no_value) == (None, 4, 0)
    # the diagnostic: the cut over the tripods with a value lies above 0.4, so P1 P3 P5 are
    # called violated and P2 not -> P3 P5 right
    assert r.value_valued == 0.5
    r = _get(rows, "audit_agreement", "any", "median", "kappa")
    assert math.isnan(r.value) and (r.n, r.n_no_value) == (4, 0)
    # the AUROC needs no cut
    assert _get(rows, "audit_agreement", "any", "median", "auroc").value == pytest.approx(2 / 3)


def test_audit_agreement_with_a_diagnostic_cut_without_a_value(tmp_path):
    # no tripod has a median, and the median's own rate sets the budget: the scorer has a
    # cut by the rule (0, at the rate 1) but its diagnostic cut has no value
    blank = [(t, "median") for t in ("t1", "t2", "t3", "t4")]
    rows = _audit(tmp_path, blank=blank, fa_from=("median", 0.35))
    assert _get(rows, "false_alarm", "tripod", "scorer", "cut").value == 0.0
    # at the cut 0 every edit is called violated: P2 P3 P5 right, P1 wrong; kappa 0
    r = _get(rows, "audit_agreement", "any", "scorer", "accuracy")
    assert (r.value, r.k, r.n, r.n_no_value) == (0.75, 3, 4, 0)
    assert math.isnan(r.value_valued)  # no value, not a number
    r = _get(rows, "audit_agreement", "any", "scorer", "kappa")
    assert (r.value, r.n, r.n_no_value) == (0.0, 4, 0) and math.isnan(r.value_valued)
    # the median is the operating readout and is read at its own cut of 0.35 in both
    # readings: P3 and P5 right, P1 (0.5, preserved) and P2 (0.1, violated) wrong; kappa
    # (.5 - .625) / .375
    r = _get(rows, "audit_agreement", "any", "median", "accuracy")
    assert (r.value, r.k, r.n, r.value_valued) == (0.5, 2, 4, 0.5)
    r = _get(rows, "audit_agreement", "any", "median", "kappa")
    assert r.value == pytest.approx(-1 / 3) and r.value_valued == pytest.approx(-1 / 3)
    # the AUROC needs no cut: as in test_agreement_with_the_audit_labels
    r = _get(rows, "audit_agreement", "any", "median", "auroc")
    assert r.value == r.value_valued == pytest.approx(2 / 3)


def test_every_report_row_names_its_source_files(tmp_path):
    rows = _audit(tmp_path)
    need = {
        "known_answer": ("scores.csv", "answers.csv"),
        "false_alarm": ("scores.csv", "answers.csv"),
        "audit_agreement": ("scores.csv", "labels.jsonl", "queue.json"),
        "rater": ("labels.jsonl", "queue.json"),
        "anchoring": ("labels.jsonl", "queue.json"),
        "editor_change": ("labels.jsonl", "queue.json", "manifest.jsonl"),
    }
    assert {r.section for r in rows} == set(need)
    for r in rows:
        for f in need[r.section]:
            assert f in r.source, (r, f)
        if r.section == "audit_agreement" and r.stat != "auroc":  # cut from the tripods
            assert "answers.csv" in r.source, r


def test_the_hidden_answers_never_reach_the_label_page(tmp_path, monkeypatch):
    d = _label_set(tmp_path)
    before = {p: p.read_bytes() for p in d.rglob("*") if p.is_file()}
    monkeypatch.setenv("GCONBENCH_RUNS_ROOT", str(tmp_path / "runs"))
    out = tmp_path / "runs" / "scorer" / "eval"
    args = [
        "--scores", str(_scores(tmp_path)),
        "--answers", str(_answers(tmp_path)),
        "--label-set", "t",
        "--manifest", str(_manifest(tmp_path)),
        "--readouts", *READOUTS,
        "--fa", "0.25",
        "--out", str(out),
    ]  # fmt: skip
    assert ev.main(args) == 0
    # the label set directory is read, never written
    assert {p: p.read_bytes() for p in d.rglob("*") if p.is_file()} == before
    # the report says nothing per item: no item id reaches it
    text = (out / "report.csv").read_text(encoding="utf-8")
    text += (out / "report.txt").read_text(encoding="utf-8")
    assert "i00" not in text
    # and it refuses to write under the label sets, which the label page serves from
    with pytest.raises(SystemExit):
        ev.main([*args[:-1], str(d.parent / "eval")])
    with pytest.raises(SystemExit):  # a set name, not a path out of runs/_labels/
        ev.main([*args[:5], "../t", *args[6:]])


def test_moved_as_removed_plus_added_counts_under_equivalent_types():
    """A moved object labelled "removed" where it was and "added" where it is is the same
    violation; strict typing keeps calling it wrong, the equivalent stat does not."""
    from gconbench.scorer.evaluation import Audit, AuditItem, _rater

    src_box = {"x0": 0.1, "y0": 0.1, "x1": 0.2, "y1": 0.2, "type": "moved"}
    dst_box = {"x0": 0.7, "y0": 0.6, "x1": 0.8, "y1": 0.7, "type": "moved"}
    dup_box = {"x0": 0.4, "y0": 0.4, "x1": 0.5, "y1": 0.5, "type": "duplicated"}

    def item(answer_boxes, label_boxes):
        return AuditItem(
            kind="constructed",
            pair_id="p",
            answer={"whole": "unchanged", "boxes": answer_boxes},
            planted=None,
            suggestion={"whole": "unchanged", "boxes": []},
            true_suggestion=None,
            label={
                "whole": "unchanged",
                "content_changed": False,
                "broken": False,
                "boxes": label_boxes,
            },
        )

    moved = item([src_box, dst_box], [{**src_box, "type": "removed"}, {**dst_box, "type": "added"}])
    reshaped = item([src_box], [{**src_box, "type": "reshaped"}])
    dup = item([dup_box], [{**dup_box, "type": "added"}])
    rows = _rater(Audit("q", "l", (moved, reshaped, dup)))
    strict = _get(rows, "rater", "all", "rater", "box_type_correct")
    equiv = _get(rows, "rater", "all", "rater", "box_type_equivalent")
    assert (strict.k, strict.n) == (0, 4)
    assert (equiv.k, equiv.n) == (3, 4)  # reshaped for a moved object stays wrong


# pooled evaluation and bootstrap intervals
#
# Several kinds for the AUROC (pooled), the answers columns ``local`` and ``cluster``, the
# pooled subsets "local" and "whole", a second set of cuts matched on preserved differences
# (like for like), and a cluster bootstrap. Scores as in ``_scores``: tripods scorer 0 0 0 1
# and median .1 .2 .3 .4; violations a1 a2 a3 m1 scorer 2 3 5 0.5 and median .05 .5 .35 1.0.

HEADER2 = ["pair_id", "type", "size_bin", "violated", "base_pair_id", "local", "cluster"]
RECOLOR = [["P1", "recolor", "", 0, ""], ["P2", "recolor", "", 0, ""]]  # (0, 0.5) and (2, 0.1)


def _answers2(tmp_path: Path, rows: list[list], header=HEADER2) -> Path:
    return _csv(tmp_path / "answers2.csv", header, rows)


def _eval2(tmp_path: Path, rows: list[list], blank=(), **kw):
    return ev.evaluate(
        ev.read_scores(_scores(tmp_path, blank)),
        answers=ev.read_answers(_answers2(tmp_path, rows)),
        readouts=READOUTS,
        **kw,
    )


def _text_cells(rows) -> list[tuple]:
    """Rows as tuples that compare equal also where a number has no value (NaN)."""
    out = []
    for r in rows:
        cells = (getattr(r, f) for f in ev.ROW_FIELDS)
        out.append(tuple("nan" if isinstance(c, float) and math.isnan(c) else c for c in cells))
    return out


def _same(x: float, y: float) -> bool:
    return x == y or (math.isnan(x) and math.isnan(y))


def test_read_answers_loads_the_optional_columns_local_and_cluster(tmp_path):
    rows = [
        ["a1", "add", "small", 1, "", "1", "crop:x"],
        ["a2", "add", "small", 1, "", "0", "crop:y"],
        ["a3", "add", "small", 1, "", "True", ""],
        ["m1", "move", "small", 1, "", "false", "crop:x"],
        ["r1", "relight", "", 0, "", "", "crop:x"],
    ]
    got = ev.read_answers(_answers2(tmp_path, rows)).rows
    assert [a.local for a in got] == [True, False, True, False, None]
    assert [a.cluster for a in got] == ["crop:x", "crop:y", None, "crop:x", "crop:x"]
    # a table without the two columns reads as before, both fields None
    got = ev.read_answers(_answers(tmp_path)).rows
    assert {a.local for a in got} == {None} and {a.cluster for a in got} == {None}
    assert ev.Answer("p", "add", "", True, None) == ev.Answer(
        "p", "add", "", True, None, None, None
    )
    with pytest.raises(ValueError, match="local"):
        ev.read_answers(_answers2(tmp_path, [["a1", "add", "small", 1, "", "maybe", ""]]))


def test_several_kinds_named_for_the_auroc_are_pooled_into_one_negative_set(tmp_path):
    rows = _known(tmp_path, RECOLOR, target_fa=0.25, auroc_against=["relight", "recolor"])
    # negatives: relight r1 (1.5, 0.0), recolor P1 (0, 0.5) and P2 (2, 0.1), pooled
    # scorer: 2 beats 1.5 and 0 and ties 2 (2.5); 3 and 5 beat all three; 0.5 beats 0
    r = _get(rows, "known_answer", "all vs relight+recolor", "scorer", "auroc")
    assert r.value == pytest.approx(9.5 / 12) and (r.n, r.n_neg) == (4, 3)
    assert r.value == auroc([2, 3, 5, 0.5], [1.5, 0, 2])
    # median: .05 beats 0 (1); .5 beats 0 and .1 and ties .5 (2.5); .35 beats two; 1.0 all
    r = _get(rows, "known_answer", "all vs relight+recolor", "median", "auroc")
    assert r.value == pytest.approx(8.5 / 12)
    assert r.value == auroc([0.05, 0.5, 0.35, 1.0], [0.0, 0.5, 0.1])
    # move/small: the scorer's 0.5 against 1.5, 0 and 2
    r = _get(rows, "known_answer", "type=move size=small vs relight+recolor", "scorer", "auroc")
    assert r.value == pytest.approx(1 / 3)
    # every AUROC row says so
    base = _known(tmp_path, RECOLOR, target_fa=0.25)
    assert all(r.subset.endswith(" vs relight+recolor") for r in rows if r.stat == "auroc")
    # the pooled negatives get their own false-alarm row at the main cuts (2026-11-28): the
    # per-kind rows summed, right after them
    pooled = [r for r in rows if r.section == "false_alarm" and r.subset == "relight+recolor"]
    assert [(r.readout, r.stat) for r in pooled] == [(rd, "fa_rate") for rd in READOUTS]
    for r in pooled:
        each = [_get(rows, "false_alarm", t, r.readout, "fa_rate") for t in ("relight", "recolor")]
        assert (r.k, r.n) == (sum(e.k for e in each), sum(e.n for e in each)) and r.n == 3
        assert r.value == r.k / r.n and r.n_no_value == sum(e.n_no_value for e in each)
    fa = [(r.subset, r.readout) for r in rows if r.section == "false_alarm"]
    assert (
        fa.index(("relight+recolor", READOUTS[0]))
        == max(fa.index((t, rd)) for t in ("relight", "recolor") for rd in READOUTS) + 1
    )
    # everything else is the row of the default
    new = {id(r) for r in pooled}
    assert [r for r in rows if r.stat != "auroc" and id(r) not in new] == [
        r for r in base if r.stat != "auroc"
    ]


def test_the_pooled_false_alarm_row_follows_the_rule_and_gets_an_interval(tmp_path):
    rows = [*_local_rows(clusters=True), ["P1", "recolor", "", 0, "", "", "crop:1"]]
    kw = dict(fa_from=("scorer", 1.0), auroc_against=["relight", "recolor"])
    # one cluster per family: every draw is the table, so the interval is the number itself
    out = _eval2(tmp_path, rows, boot=25, **kw)
    for rd in READOUTS:
        r = _get(out, "false_alarm", "relight+recolor", rd, "fa_rate")
        assert r.n == 2 and (r.lo, r.hi, r.n_clusters, r.boot_no_value) == (r.value, r.value, 1, 0)
    # a content-only pair without a value is a false alarm in the pooled row too
    blank = _eval2(tmp_path, rows, blank=(("r1", "median"),), **kw)
    r = _get(blank, "false_alarm", "relight+recolor", "median", "fa_rate")
    assert r.n_no_value == 1 and r.k >= 1
    # one kind for the AUROC: no pooled row (its per-kind row is the pooled one)
    one = _eval2(tmp_path, rows, fa_from=("scorer", 1.0), auroc_against=["relight"])
    assert not [r for r in one if "+" in r.subset]


def test_a_pooled_name_that_is_also_a_kind_of_the_table_is_refused(tmp_path):
    rows = [*_local_rows(), ["P1", "relight+recolor", "", 0, "", "", ""]]
    rows += [["P2", "recolor", "", 0, "", "", ""]]
    with pytest.raises(ValueError, match=r"relight\+recolor"):
        _eval2(tmp_path, rows, target_fa=0.25, auroc_against=["relight", "recolor"])


def test_one_kind_for_the_auroc_keeps_the_label_of_before(tmp_path):
    one = _known(tmp_path, RECOLOR, target_fa=0.25, auroc_against="relight")
    assert _known(tmp_path, RECOLOR, target_fa=0.25, auroc_against=["relight"]) == one
    assert _get(one, "known_answer", "all vs relight", "scorer", "auroc").n_neg == 1
    default = _known(tmp_path, RECOLOR, target_fa=0.25)
    assert _known(tmp_path, RECOLOR, target_fa=0.25, auroc_against=["tripod"]) == default
    assert not any(" vs " in r.subset for r in default)
    # the tripods can be pooled with another kind; then the label names both
    rows = _known(tmp_path, RECOLOR, target_fa=0.25, auroc_against=["tripod", "relight"])
    r = _get(rows, "known_answer", "all vs tripod+relight", "scorer", "auroc")
    assert r.n_neg == 5 and r.value == auroc([2, 3, 5, 0.5], [0, 0, 0, 1, 1.5])


def test_every_kind_named_for_the_auroc_must_exist_and_be_preserved(tmp_path):
    with pytest.raises(ValueError, match="nope"):
        _known(tmp_path, RECOLOR, target_fa=0.25, auroc_against=["relight", "nope"])
    with pytest.raises(ValueError, match="violated"):
        _known(tmp_path, RECOLOR, target_fa=0.25, auroc_against=["relight", "add"])
    with pytest.raises(ValueError, match="twice"):
        _known(tmp_path, RECOLOR, target_fa=0.25, auroc_against=["relight", "relight"])


def _local_rows(marks=("1", "1", "1", "0"), clusters=False) -> list[list]:
    rows = [
        *[[f"t{i}", "tripod", "", 0, "", "", ""] for i in (1, 2, 3, 4)],
        ["a1", "add", "small", 1, "", marks[0], ""],
        ["a2", "add", "small", 1, "", marks[1], ""],
        ["a3", "add", "large", 1, "", marks[2], ""],
        ["m1", "move", "small", 1, "", marks[3], ""],
        ["r1", "relight", "", 0, "", "", ""],
    ]
    if clusters:  # one cluster per family
        rows = [[*r[:6], "view:1" if r[1] == "tripod" else "crop:1"] for r in rows]
    return rows


def test_local_and_whole_are_pooled_subsets_right_after_all(tmp_path):
    rows = _eval2(tmp_path, _local_rows(), target_fa=0.25)
    order = list(dict.fromkeys(r.subset for r in rows if r.section == "known_answer"))
    assert order[:4] == ["all", "local", "whole", "type=add"]
    # local a1 a2 a3: scorer 2 3 5 above every tripod; median .05 .5 .35 -> (0 + 4 + 3) / 12
    r = _get(rows, "known_answer", "local", "scorer", "auroc")
    assert (r.value, r.n, r.n_neg) == (1.0, 3, 4)
    assert _get(rows, "known_answer", "local", "median", "auroc").value == pytest.approx(7 / 12)
    # whole m1: scorer 0.5 beats three of four tripods; median 1.0 beats all
    r = _get(rows, "known_answer", "whole", "scorer", "auroc")
    assert (r.value, r.n, r.n_neg) == (0.75, 1, 4)
    assert _get(rows, "known_answer", "whole", "median", "auroc").value == 1.0
    # hit rates at the matched cuts (scorer 1, median 0.4)
    r = _get(rows, "known_answer", "local", "scorer", "hit_rate")
    assert (r.value, r.k, r.n, r.n_no_value) == (1.0, 3, 3, 0)
    r = _get(rows, "known_answer", "whole", "scorer", "hit_rate")
    assert (r.value, r.k, r.n) == (0.0, 0, 1)
    r = _get(rows, "known_answer", "local", "median", "hit_rate")
    assert (r.k, r.n) == (1, 3)
    r = _get(rows, "known_answer", "whole", "median", "hit_rate")
    assert (r.k, r.n) == (1, 1)
    # every other row is the row of a table without the column
    base = _known(tmp_path, target_fa=0.25)
    rest = [r for r in rows if r.subset not in ("local", "whole")]
    assert [(r.subset, r.readout, r.stat, r.value, r.k, r.n, r.n_neg) for r in rest] == [
        (r.subset, r.readout, r.stat, r.value, r.k, r.n, r.n_neg) for r in base
    ]
    # the AUROC rows of the two subsets carry the kinds they are read against
    rows = _eval2(tmp_path, _local_rows(), target_fa=0.25, auroc_against="relight")
    assert _get(rows, "known_answer", "local vs relight", "scorer", "auroc").n == 3
    assert _get(rows, "known_answer", "whole vs relight", "scorer", "auroc").n == 1
    assert _get(rows, "known_answer", "whole", "scorer", "hit_rate").n == 1


def test_violations_with_and_without_the_local_mark_stop_the_read(tmp_path):
    with pytest.raises(ValueError, match=r"answers2\.csv"):  # no silent default
        _eval2(tmp_path, _local_rows(("1", "1", "", "0")), target_fa=0.25)
    # no violated row carries the mark: nothing changes
    rows = _eval2(tmp_path, _local_rows(("", "", "", "")), target_fa=0.25)
    assert not any(r.subset in ("local", "whole") for r in rows)
    # a subset without a pair is not written
    rows = _eval2(tmp_path, _local_rows(("1", "1", "1", "1")), target_fa=0.25)
    assert {r.subset for r in rows if r.subset in ("local", "whole")} == {"local"}


# like for like: the content-only pairs are differences to the base b (1.0, 0.4), as the
# violation w is
LIKE = [
    ["w", "paste", "small", 1, "b"],  # scorer 1.5 - 1 = 0.5, median 0.9 - 0.4 = 0.5
    ["P1", "recolor", "", 0, "b"],  # scorer 0 - 1 = -1, median 0.5 - 0.4 = 0.1
    ["P2", "recolor", "", 0, "b"],  # scorer 2 - 1 = 1, median 0.1 - 0.4 = -0.3
    ["P3", "retex", "", 0, "b"],  # scorer 0.5 - 1 = -0.5, median 0.9 - 0.4 = 0.5
    ["P5", "retex", "", 0, "b"],  # scorer 3 - 1 = 2, median 0.6 - 0.4 = 0.2
]
KINDS = ["recolor", "retex"]
POOLED = "recolor+retex"


def test_like_for_like_cuts_are_matched_on_the_preserved_differences(tmp_path):
    rows = _known(tmp_path, LIKE, fa_from=("scorer", 1.0), match_also_on=KINDS)
    # the scorer's differences on the four content-only pairs are -1, 1, -0.5, 2: at its cut
    # of 1 two of four are at or above, so the second reading is matched at 0.5. The first
    # reading keeps the tripods (one of four at or above 1)
    assert _get(rows, "false_alarm", "tripod", "-", "target_fa").value == 0.25
    r = _get(rows, "false_alarm_like", POOLED, "scorer", "operating_cut")
    assert (r.value, r.k, r.n, r.n_no_value) == (1.0, None, None, None)
    r = _get(rows, "false_alarm_like", POOLED, "-", "target_fa")
    assert (r.value, r.k, r.n, r.n_no_value, r.value_valued) == (0.5, 2, 4, 0, 0.5)
    # the cut is the smallest with at most two of the four at or above
    r = _get(rows, "false_alarm_like", POOLED, "scorer", "cut")
    assert (r.value, r.n_no_value, r.value_valued) == (1.0, 0, 1.0)
    r = _get(rows, "false_alarm_like", POOLED, "median", "cut")  # of -0.3, 0.1, 0.2, 0.5
    assert (r.value, r.n_no_value, r.value_valued) == (0.6 - 0.4, 0, 0.6 - 0.4)
    for rd in READOUTS:
        r = _get(rows, "false_alarm_like", POOLED, rd, "fa_rate")
        assert (r.value, r.k, r.n, r.n_no_value, r.value_valued) == (0.5, 2, 4, 0, 0.5)
    # each kind alone at these cuts
    got = {
        (kind, rd): (r.k, r.n)
        for kind in KINDS
        for rd in READOUTS
        for r in [_get(rows, "false_alarm_like", kind, rd, "fa_rate")]
    }
    assert got == {
        ("recolor", "scorer"): (1, 2),
        ("retex", "scorer"): (1, 2),
        ("recolor", "median"): (0, 2),
        ("retex", "median"): (2, 2),
    }
    # the violations at these cuts: scorer 2 3 5 0.5 and the difference 0.5 at 1; median
    # .05 .5 .35 1.0 and the difference 0.5 at 0.2
    r = _get(rows, "known_answer_like", "all", "scorer", "hit_rate")
    assert (r.value, r.k, r.n, r.n_no_value, r.value_valued) == (0.6, 3, 5, 0, 0.6)
    r = _get(rows, "known_answer_like", "all", "median", "hit_rate")
    assert (r.value, r.k, r.n) == (0.8, 4, 5)
    assert _get(rows, "known_answer_like", "type=paste", "scorer", "hit_rate").k == 0
    assert _get(rows, "known_answer_like", "type=paste size=small", "median", "hit_rate").k == 1
    # no AUROC in the second reading; its sections follow the known answers; the first
    # reading is the same with and without the option
    assert {r.stat for r in rows if r.section == "known_answer_like"} == {"hit_rate"}
    sections = list(dict.fromkeys(r.section for r in rows))
    assert sections == ["false_alarm", "known_answer", "false_alarm_like", "known_answer_like"]
    base = _known(tmp_path, LIKE, fa_from=("scorer", 1.0))
    assert [r for r in rows if not r.section.endswith("_like")] == base
    assert all("answers.csv" in r.source and "scores.csv" in r.source for r in rows)


def test_like_for_like_at_a_rate_given_by_hand(tmp_path):
    rows = _known(tmp_path, LIKE, target_fa=0.25, match_also_on=KINDS)
    r = _get(rows, "false_alarm_like", POOLED, "-", "target_fa")  # no pairs behind it
    assert (r.value, r.k, r.n, r.n_no_value, r.value_valued) == (0.25, None, None, None, None)
    assert not any(r.stat == "operating_cut" for r in rows)
    # one of four at or above: the largest difference of each readout
    assert _get(rows, "false_alarm_like", POOLED, "scorer", "cut").value == 2.0
    assert _get(rows, "false_alarm_like", POOLED, "median", "cut").value == 0.5
    r = _get(rows, "known_answer_like", "all", "scorer", "hit_rate")  # 2 3 5 of five
    assert (r.k, r.n) == (3, 5)
    r = _get(rows, "known_answer_like", "all", "median", "hit_rate")  # .5 1.0 and w's 0.5
    assert (r.k, r.n) == (3, 5)


def test_like_for_like_on_one_kind_writes_its_rate_once(tmp_path):
    rows = _known(tmp_path, LIKE, target_fa=0.5, match_also_on=["recolor"])
    # the scorer's differences -1 and 1: one of two at or above the cut 1
    r = _get(rows, "false_alarm_like", "recolor", "scorer", "fa_rate")  # exactly one such row
    assert (r.value, r.k, r.n) == (0.5, 1, 2)
    assert _get(rows, "false_alarm_like", "recolor", "scorer", "cut").value == 1.0
    assert _known(tmp_path, LIKE, target_fa=0.5, match_also_on="recolor") == rows


def test_like_for_like_kinds_must_exist_and_be_preserved(tmp_path):
    with pytest.raises(ValueError, match="nope"):
        _known(tmp_path, LIKE, target_fa=0.25, match_also_on=["recolor", "nope"])
    with pytest.raises(ValueError, match="violated"):
        _known(tmp_path, LIKE, target_fa=0.25, match_also_on=["recolor", "paste"])
    with pytest.raises(ValueError, match="twice"):
        _known(tmp_path, LIKE, target_fa=0.25, match_also_on=["recolor", "recolor"])


def test_pairs_without_a_value_in_the_like_for_like_reading(tmp_path):
    kw = {"fa_from": ("scorer", 1.0), "match_also_on": KINDS}
    # P1 has no median, so its difference has none: a false alarm at every cut. The budget
    # of two of four is P1 and the 0.5, so the cut is 0.5
    rows = _known(tmp_path, LIKE, blank=[("P1", "median")], **kw)
    r = _get(rows, "false_alarm_like", POOLED, "median", "cut")
    assert (r.value, r.n_no_value, r.value_valued) == (0.5, 1, 0.5)
    r = _get(rows, "false_alarm_like", POOLED, "median", "fa_rate")
    assert (r.value, r.k, r.n, r.n_no_value) == (0.5, 2, 4, 1)
    assert r.value_valued == pytest.approx(1 / 3)  # 0.5 of -0.3, 0.2, 0.5
    r = _get(rows, "false_alarm_like", "recolor", "median", "fa_rate")  # P1 counts, -0.3 not
    assert (r.value, r.k, r.n, r.n_no_value) == (0.5, 1, 2, 1)
    r = _get(rows, "false_alarm_like", "retex", "median", "fa_rate")
    assert (r.value, r.k, r.n, r.n_no_value) == (0.5, 1, 2, 0)
    # the readout with every value is read as without the blank
    assert _get(rows, "false_alarm_like", POOLED, "scorer", "cut").value == 1.0
    # a violation without a value is a hit at the like-for-like cut too
    rows = _known(tmp_path, LIKE, blank=[("w", "median")], **kw)
    r = _get(rows, "known_answer_like", "type=paste", "median", "hit_rate")
    assert (r.value, r.k, r.n, r.n_no_value) == (1.0, 1, 1, 1)
    assert math.isnan(r.value_valued)
    # the target rate from an operating cut counts the preserved pairs without a value
    rows = _known(
        tmp_path, LIKE, blank=[("P1", "median")], fa_from=("median", 0.2), match_also_on=KINDS
    )
    r = _get(rows, "false_alarm_like", POOLED, "-", "target_fa")  # P1 and 0.5; 0.6 - 0.4 < 0.2
    assert (r.value, r.k, r.n, r.n_no_value) == (0.5, 2, 4, 1)
    assert r.value_valued == pytest.approx(1 / 3)


def test_a_like_for_like_cut_without_a_value_gives_rates_without_a_value(tmp_path):
    blank = [("P1", "median"), ("P3", "median")]  # two of four: over the budget of 0.25
    rows = _known(tmp_path, LIKE, blank=blank, target_fa=0.25, match_also_on=KINDS)
    r = _get(rows, "false_alarm_like", POOLED, "median", "cut")
    assert math.isnan(r.value) and r.n_no_value == 2
    assert r.value_valued == np.nextafter(0.6 - 0.4, np.inf)  # over -0.3 and 0.2 alone
    for section, subset, stat in (
        ("false_alarm_like", POOLED, "fa_rate"),
        ("false_alarm_like", "recolor", "fa_rate"),
        ("known_answer_like", "all", "hit_rate"),
        ("known_answer_like", "type=add size=small", "hit_rate"),
    ):
        r = _get(rows, section, subset, "median", stat)
        assert math.isnan(r.value) and r.k is None, (subset, stat)  # no value, never 0
    r = _get(rows, "known_answer_like", "all", "median", "hit_rate")
    assert (r.n, r.n_no_value, r.value_valued) == (5, 0, 0.8)  # the diagnostic keeps a cut
    # the readout with every value, and the first reading, are read as before
    assert _get(rows, "false_alarm_like", POOLED, "scorer", "cut").value == 2.0
    assert _get(rows, "false_alarm", "tripod", "median", "cut").value == 0.4
    assert _get(rows, "known_answer", "all", "median", "hit_rate").k is not None
    # the base without a value: no difference has one, so no cut in either reading
    rows = _known(tmp_path, LIKE, blank=[("b", "median")], target_fa=0.5, match_also_on=KINDS)
    r = _get(rows, "false_alarm_like", POOLED, "median", "cut")
    assert math.isnan(r.value) and r.n_no_value == 4 and math.isnan(r.value_valued)


# the cluster bootstrap

RD3 = ("a", "w", "d")


def _boot_tables(tmp_path: Path, seed: int = 0) -> tuple[Path, Path]:
    """A random table with ties and pairs without a value: 5 views of 4 tripods; 6 crops,
    each with two bases and, per base, two content-only kinds and violations of two types
    in two sizes (one type local, one whole picture); one type that lives in one crop only."""
    rng = np.random.default_rng(seed)
    scores, answers = [], []

    def score(pid: str, lo: float, hi: float) -> None:
        def cell(p_none: float):
            return "" if rng.random() < p_none else round(float(rng.uniform(lo, hi)), 1)

        scores.append([pid, cell(0.0), cell(0.1), cell(0.1)])

    for v in range(5):
        for i in range(4):
            score(f"t{v}_{i}", 0.0, 1.0)
            answers.append([f"t{v}_{i}", "tripod", "", 0, "", "", f"view:{v}"])
    for c in range(6):
        for e in range(2):
            base = f"b{c}_{e}"
            score(base, 0.0, 1.0)
            for kind in KINDS:
                score(f"{kind}{c}_{e}", 0.0, 1.5)
                answers.append([f"{kind}{c}_{e}", kind, "", 0, base, "", f"crop:{c}"])
            for typ, local, sizes in (("paste", 1, ("s", "l")), ("shift", 0, ("2px", "8px"))):
                for s in sizes:
                    score(f"{typ}{c}_{e}_{s}", 0.3, 2.5)
                    answers.append([f"{typ}{c}_{e}_{s}", typ, s, 1, base, local, f"crop:{c}"])
    score("rare0", 0.3, 2.5)
    answers.append(["rare0", "rare", "", 1, "b0_0", 1, "crop:0"])
    return (
        _csv(tmp_path / "boot_scores.csv", ["pair_id", *RD3], scores),
        _csv(tmp_path / "boot_answers.csv", HEADER2, answers),
    )


BOOT_KW = {
    "readouts": RD3,
    "fa_from": ("a", 0.5),
    "auroc_against": KINDS,
    "match_also_on": KINDS,
}


def _key(r) -> tuple[str, str, str, str]:
    return (r.section, r.subset, r.readout, r.stat)


def test_a_bootstrap_draw_equals_the_plain_reading_of_the_materialised_resample(tmp_path):
    s, a = _boot_tables(tmp_path)
    scores, answers = ev.read_scores(s), ev.read_answers(a)
    boot = 40
    compared = without_value = absent = 0
    # the scorer's own rate at two operating cuts (the higher one leaves a budget that the
    # pairs without a value often exceed), and a rate given by hand
    for fa in ({"fa_from": ("a", 0.5)}, {"fa_from": ("a", 0.9)}, {"target_fa": 0.1}):
        kw = {**BOOT_KW, "fa_from": None, **fa}
        weights, draws = ev.bootstrap_draws(scores, answers, boot=boot, seed=3, **kw)
        assert weights.shape == (len(answers.rows), boot)
        assert np.array_equal(weights, ev.bootstrap_weights(answers, boot, 3))
        full = {_key(r): r for r in ev.evaluate(scores, answers=answers, **kw)}
        # every number of the known answers that is not given by hand is drawn
        if "fa_from" in fa:  # the operating cut, which is also the cut of its readout
            by_hand = {k for k in full if k[3] == "operating_cut" or k[2:] == ("a", "cut")}
        else:
            by_hand = {k for k in full if k[3] == "target_fa"}
        assert by_hand and set(draws) == set(full) - by_hand
        for b in range(boot):
            rows = tuple(
                r for r, k in zip(answers.rows, weights[:, b], strict=True) for _ in range(k)
            )
            again = ev.evaluate(scores, answers=ev.Answers(a.name, rows), **kw)
            plain = {_key(r): r for r in again}
            assert set(plain) <= set(full)
            for key, d in draws.items():
                if key not in plain:  # no pair of the subset is in the draw
                    assert math.isnan(d[b]), (b, key)
                    absent += 1
                    continue
                assert _same(float(d[b]), plain[key].value), (b, key, d[b], plain[key].value)
                compared += 1
                without_value += math.isnan(d[b])
    # the comparison met draws without a value (a cut over the budget) and absent subsets
    assert compared > 12000 and without_value > 100 and absent > 100


def test_a_bootstrap_draw_by_hand_with_the_three_shared_functions(tmp_path):
    s, a = _boot_tables(tmp_path)
    scores, answers = ev.read_scores(s), ev.read_answers(a)
    weights, draws = ev.bootstrap_draws(scores, answers, boot=12, seed=5, **BOOT_KW)

    for b in range(12):

        def rep(pick, rd, b=b):
            """The scores of the picked answers, each as often as it is in the draw."""
            return [
                ev._answer_score(scores, r, rd)
                for r, k in zip(answers.rows, weights[:, b], strict=True)
                if pick(r)
                for _ in range(k)
            ]

        def tripod(r):
            return r.type == "tripod"

        def content(r):
            return r.type in KINDS

        def local(r):
            return r.violated and r.local

        def whole(r):
            return r.violated and not r.local

        # the first reading: the rate of a on the tripods at 0.5, d matched to it
        target = rate_at(rep(tripod, "a"), 0.5)
        assert _same(draws[("false_alarm", "tripod", "-", "target_fa")][b], target)
        cut = matched_cut(rep(tripod, "d"), target)
        assert _same(draws[("false_alarm", "tripod", "d", "cut")][b], cut)
        got = draws[("false_alarm", "tripod", "d", "fa_rate")][b]
        assert _same(got, rate_at(rep(tripod, "d"), cut))
        got = draws[("known_answer", "local", "d", "hit_rate")][b]
        assert _same(got, rate_at(rep(local, "d"), cut))
        got = draws[("false_alarm", "retex", "d", "fa_rate")][b]
        assert _same(got, rate_at(rep(lambda r: r.type == "retex", "d"), cut))
        # the operating readout a is read at its own cut of 0.5, not at a matched one
        assert _same(draws[("false_alarm", "tripod", "a", "fa_rate")][b], target)
        got = draws[("known_answer", "local", "a", "hit_rate")][b]
        assert _same(got, rate_at(rep(local, "a"), 0.5))
        got = draws[("known_answer_like", "whole", "a", "hit_rate")][b]
        assert _same(got, rate_at(rep(whole, "a"), 0.5))
        assert ("false_alarm", "tripod", "a", "cut") not in draws
        assert ("false_alarm_like", POOLED, "a", "cut") not in draws
        # the AUROC against the pooled content-only pairs
        got = draws[("known_answer", f"local vs {POOLED}", "d", "auroc")][b]
        assert _same(got, auroc(rep(local, "d"), rep(content, "d")))
        got = draws[("known_answer", f"whole vs {POOLED}", "w", "auroc")][b]
        assert _same(got, auroc(rep(whole, "w"), rep(content, "w")))
        # the second reading: the rate of a on the content-only differences, w matched to it
        like = rate_at(rep(content, "a"), 0.5)
        assert _same(draws[("false_alarm_like", POOLED, "-", "target_fa")][b], like)
        cut = matched_cut(rep(content, "w"), like)
        assert _same(draws[("false_alarm_like", POOLED, "w", "cut")][b], cut)
        got = draws[("known_answer_like", "whole", "w", "hit_rate")][b]
        assert _same(got, rate_at(rep(whole, "w"), cut))
        got = draws[("false_alarm_like", "recolor", "w", "fa_rate")][b]
        assert _same(got, rate_at(rep(lambda r: r.type == "recolor", "w"), cut))


def test_the_bootstrap_resamples_the_clusters_of_each_family_on_its_own(tmp_path):
    _, a = _boot_tables(tmp_path)
    answers = ev.read_answers(a)
    w = ev.bootstrap_weights(answers, 30, 1)
    assert np.array_equal(w, ev.bootstrap_weights(answers, 30, 1))
    assert not np.array_equal(w, ev.bootstrap_weights(answers, 30, 2))
    trip = np.array([r.type == "tripod" for r in answers.rows])
    cluster = np.array([r.cluster for r in answers.rows])
    # every pair of a cluster is in a draw as often as its cluster
    for c in set(cluster):
        assert (w[cluster == c] == w[cluster == c][0]).all()
    # as many clusters as the family has: 5 views of 4 tripods, 6 crops
    views = np.array([w[cluster == f"view:{v}"][0] for v in range(5)])
    crops = np.array([w[cluster == f"crop:{c}"][0] for c in range(6)])
    assert (views.sum(axis=0) == 5).all() and (crops.sum(axis=0) == 6).all()
    assert (w[trip].sum(axis=0) == 20).all()
    # the floor reader's convention: one generator from the seed, the clusters in sorted
    # order, drawn with replacement; in each draw the tripods first, then the others
    rng = np.random.default_rng(1)
    for b in range(30):
        assert np.array_equal(views[:, b], np.bincount(rng.integers(0, 5, size=5), minlength=5))
        assert np.array_equal(crops[:, b], np.bincount(rng.integers(0, 6, size=6), minlength=6))


def test_the_interval_is_the_percentile_range_of_the_draws_with_a_value(tmp_path):
    s, a = _boot_tables(tmp_path)
    scores, answers = ev.read_scores(s), ev.read_answers(a)
    boot = 40
    rows = ev.evaluate(scores, answers=answers, boot=boot, seed=3, **BOOT_KW)
    _, draws = ev.bootstrap_draws(scores, answers, boot=boot, seed=3, **BOOT_KW)
    # the numbers themselves are those of a run without intervals
    plain = ev.evaluate(scores, answers=answers, **BOOT_KW)
    assert [c[:-4] for c in _text_cells(rows)] == [c[:-4] for c in _text_cells(plain)]
    assert all(c[-4:] == (None, None, None, None) for c in _text_cells(plain))
    left_out = 0
    for r in rows:
        if _key(r) not in draws:  # a cut given by hand, also as the cut of its readout
            assert r.stat == "operating_cut" or (r.readout, r.stat) == ("a", "cut")
            assert (r.lo, r.hi, r.n_clusters, r.boot_no_value) == (None, None, None, None)
            continue
        d = draws[_key(r)]
        ok = d[~np.isnan(d)]
        assert r.boot_no_value == boot - len(ok)
        left_out += r.boot_no_value
        if len(ok):
            assert (r.lo, r.hi) == (float(np.quantile(ok, 0.025)), float(np.quantile(ok, 0.975)))
            assert r.lo <= r.hi
        else:
            assert math.isnan(r.lo) and math.isnan(r.hi)
    assert left_out > 0
    # the clusters behind a row: the positives of an AUROC, the population of a rate or cut
    assert _get(rows, "false_alarm", "tripod", "w", "cut").n_clusters == 5
    assert _get(rows, "false_alarm", "tripod", "a", "cut").n_clusters is None
    assert _get(rows, "false_alarm", "tripod", "a", "fa_rate").n_clusters == 5
    assert _get(rows, "false_alarm", "tripod", "-", "target_fa").n_clusters == 5
    assert _get(rows, "false_alarm", "retex", "a", "fa_rate").n_clusters == 6
    assert _get(rows, "known_answer", f"all vs {POOLED}", "a", "auroc").n_clusters == 6
    assert _get(rows, "false_alarm_like", POOLED, "-", "target_fa").n_clusters == 6
    assert _get(rows, "false_alarm_like", POOLED, "w", "cut").n_clusters == 6
    r = _get(rows, "known_answer", "type=rare", "a", "hit_rate")  # in one crop only
    assert r.n_clusters == 1 and 0 < r.boot_no_value < boot
    r = _get(rows, "known_answer_like", "type=rare", "a", "hit_rate")
    assert r.n_clusters == 1 and 0 < r.boot_no_value < boot


def test_the_bootstrap_is_deterministic_in_its_seed(tmp_path):
    s, a = _boot_tables(tmp_path)
    scores, answers = ev.read_scores(s), ev.read_answers(a)
    one = ev.evaluate(scores, answers=answers, boot=30, seed=1, **BOOT_KW)
    two = ev.evaluate(scores, answers=answers, boot=30, seed=1, **BOOT_KW)
    other = ev.evaluate(scores, answers=answers, boot=30, seed=2, **BOOT_KW)
    assert _text_cells(one) == _text_cells(two)
    assert _text_cells(one) != _text_cells(other)
    assert ev.as_text(one) == ev.as_text(two)


def test_one_cluster_per_family_gives_an_interval_without_width(tmp_path):
    # every draw is the table itself, so every end of an interval is the number
    rows = _eval2(tmp_path, _local_rows(clusters=True), fa_from=("scorer", 1.0), boot=25)
    assert len(rows) > 30
    for r in rows:
        if r.stat == "operating_cut" or (r.readout, r.stat) == ("scorer", "cut"):
            assert (r.lo, r.hi, r.n_clusters, r.boot_no_value) == (None, None, None, None)
            continue
        assert (r.lo, r.hi, r.n_clusters, r.boot_no_value) == (r.value, r.value, 1, 0), r


def test_a_draw_without_a_value_is_left_out_and_counted(tmp_path):
    # the move m1 stands alone in crop 2 of two crops: a draw without that crop has no
    # whole-picture move, so its numbers have no value in that draw. The tripods are one
    # view, so the cut is the same in every draw and so is the hit rate when it has a value
    rows = _local_rows(clusters=True)
    rows = [[*r[:6], "crop:2"] if r[0] == "m1" else r for r in rows]
    answers = ev.read_answers(_answers2(tmp_path, rows))
    boot = 60
    w = ev.bootstrap_weights(answers, boot, 0)
    gone = int((w[[r.pair_id for r in answers.rows].index("m1")] == 0).sum())
    assert 0 < gone < boot
    out = _eval2(tmp_path, rows, fa_from=("scorer", 1.0), boot=boot)
    r = _get(out, "known_answer", "whole", "median", "hit_rate")
    assert (r.value, r.lo, r.hi, r.n_clusters, r.boot_no_value) == (1.0, 1.0, 1.0, 1, gone)
    r = _get(out, "known_answer", "whole", "scorer", "auroc")
    assert (r.value, r.lo, r.hi, r.n_clusters, r.boot_no_value) == (0.75, 0.75, 0.75, 1, gone)
    r = _get(out, "known_answer", "all", "scorer", "auroc")  # the three adds are in crop 1
    assert r.n_clusters == 2 and r.boot_no_value == 0 and r.lo <= r.value <= r.hi


def test_the_bootstrap_needs_a_cluster_on_every_row(tmp_path):
    with pytest.raises(ValueError, match="cluster"):
        _eval2(tmp_path, _local_rows(), target_fa=0.25, boot=10)
    rows = _local_rows(clusters=True)
    rows[-1][6] = ""  # the content-only pair
    with pytest.raises(ValueError, match=r"answers2\.csv"):
        _eval2(tmp_path, rows, target_fa=0.25, boot=10)
    with pytest.raises(ValueError, match="boot"):
        _eval2(tmp_path, _local_rows(clusters=True), target_fa=0.25, boot=-1)
    # without the bootstrap the column is not needed
    assert _eval2(tmp_path, _local_rows(), target_fa=0.25)


def test_constants_and_the_audit_sections_get_no_interval(tmp_path):
    d = _label_set(tmp_path)
    out = ev.evaluate(
        ev.read_scores(_scores(tmp_path)),
        answers=ev.read_answers(_answers2(tmp_path, _local_rows(clusters=True))),
        audit=ev.read_audit(d),
        readouts=READOUTS,
        target_fa=0.25,
        boot=20,
    )
    assert {r.section for r in out} >= {"known_answer", "false_alarm", "audit_agreement", "rater"}
    for r in out:
        # a rate given by hand is a constant; the audit agreement keeps the main cuts
        drawn = r.section in ("known_answer", "false_alarm") and r.stat != "target_fa"
        assert (r.lo is not None) == drawn, r
        assert (r.n_clusters is not None) == drawn and (r.boot_no_value is not None) == drawn, r
    # the audit agreement is the same with and without the like-for-like reading
    kw = {"audit": ev.read_audit(d), "readouts": READOUTS, "target_fa": 0.25}
    scores = ev.read_scores(_scores(tmp_path))
    answers = ev.read_answers(_answers(tmp_path, LIKE))
    plain = ev.evaluate(scores, answers=answers, **kw)
    like = ev.evaluate(scores, answers=answers, match_also_on=KINDS, **kw)
    rest = [r for r in like if not r.section.endswith("_like")]
    assert _text_cells(rest) == _text_cells(plain)
    order = list(dict.fromkeys(r.section for r in like))
    assert order[:5] == [
        "false_alarm", "known_answer", "false_alarm_like", "known_answer_like", "audit_agreement"
    ]  # fmt: skip


def test_the_interval_is_appended_to_the_line_and_stands_at_the_end_of_the_csv(tmp_path):
    rows = _local_rows(clusters=True)
    plain = _eval2(tmp_path, rows, fa_from=("scorer", 1.0))
    boot = _eval2(tmp_path, rows, fa_from=("scorer", 1.0), boot=20)
    old, new = ev.as_text(plain).splitlines(), ev.as_text(boot).splitlines()
    assert len(old) == len(new)
    for o, n in zip(old, new, strict=True):
        assert n.startswith(o), (o, n)
    assert not any("lo=" in o for o in old)
    line = next(n for n in new if n.split()[:3] == ["local", "scorer", "auroc"])
    assert line.endswith("valued=1  lo=1 hi=1  clusters=1  boot_no_value=0")
    line = next(n for n in new if " operating_cut " in n)
    assert "lo=" not in line
    ev.write_csv(tmp_path / "report.csv", boot)
    with (tmp_path / "report.csv").open(newline="", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        cells = {(c["subset"], c["readout"], c["stat"]): c for c in reader}
        assert reader.fieldnames[-4:] == ["lo", "hi", "n_clusters", "boot_no_value"]
    c = cells[("local", "scorer", "auroc")]
    assert (c["lo"], c["hi"], c["n_clusters"], c["boot_no_value"]) == ("1.0", "1.0", "1", "0")
    c = cells[("tripod", "scorer", "operating_cut")]
    assert (c["lo"], c["hi"], c["n_clusters"], c["boot_no_value"]) == ("", "", "", "")


def test_cli_takes_the_options_of_the_read(tmp_path, monkeypatch):
    monkeypatch.setenv("GCONBENCH_RUNS_ROOT", str(tmp_path / "runs"))
    s, a = _boot_tables(tmp_path)
    out = tmp_path / "runs" / "scorer" / "read"
    args = [
        "--scores", str(s),
        "--answers", str(a),
        "--readouts", *RD3,
        "--fa-from", "a:0.5",
        "--auroc-against", *KINDS,
        "--match-also-on", *KINDS,
        "--boot", "20",
        "--seed", "3",
        "--out", str(out),
    ]  # fmt: skip
    assert ev.main(args) == 0
    want = ev.evaluate(ev.read_scores(s), answers=ev.read_answers(a), boot=20, seed=3, **BOOT_KW)
    assert (out / "report.txt").read_text(encoding="utf-8") == ev.as_text(want)
    with (out / "report.csv").open(newline="", encoding="utf-8") as fh:
        cells = {
            (c["section"], c["subset"], c["readout"], c["stat"]): c for c in csv.DictReader(fh)
        }
    c = cells[("known_answer", f"local vs {POOLED}", "a", "auroc")]
    assert c["lo"] != "" and c["n_clusters"] == "6"
    assert ("known_answer_like", "whole", "w", "hit_rate") in cells
    assert ("false_alarm_like", POOLED, "d", "cut") in cells
    # the defaults are those of before: the tripods, no second reading, no interval
    assert ev.main([*args[:10], "--out", str(out) + "_plain"]) == 0
    with (Path(str(out) + "_plain") / "report.csv").open(newline="", encoding="utf-8") as fh:
        plain = list(csv.DictReader(fh))
    assert not any(" vs " in c["subset"] or c["section"].endswith("_like") for c in plain)
    assert {c["lo"] for c in plain} == {""}


# the operating readout at its own cut (B2, 2026-11-27)
#
# Under fa_from the operating readout is read at the operating cut itself, in both readings,
# in the diagnostic and in every bootstrap draw. Only the other readouts are matched.


def test_the_operating_readout_is_read_at_its_own_cut(tmp_path):
    # tripods of the scorer: 0 0 0 1. At its cut of 0.5 one of four is at or above, so the
    # median is matched at 0.25. The scorer keeps 0.5; the cut matched on its own tripods
    # would be 1, the smallest of its values within the budget
    rows = _known(tmp_path, fa_from=("scorer", 0.5))
    assert matched_cut([0, 0, 0, 1], 0.25) == 1.0
    assert _get(rows, "false_alarm", "tripod", "-", "target_fa").value == 0.25
    r = _get(rows, "false_alarm", "tripod", "scorer", "cut")
    assert (r.value, r.n_no_value, r.value_valued) == (0.5, 0, 0.5)
    r = _get(rows, "false_alarm", "tripod", "scorer", "fa_rate")  # the target rate again
    assert (r.value, r.k, r.n, r.n_no_value, r.value_valued) == (0.25, 1, 4, 0, 0.25)
    # 2 3 5 0.5 at 0.5: all four (three of them at a cut of 1)
    r = _get(rows, "known_answer", "all", "scorer", "hit_rate")
    assert (r.value, r.k, r.n, r.n_no_value, r.value_valued) == (1.0, 4, 4, 0, 1.0)
    r = _get(rows, "known_answer", "type=move size=small", "scorer", "hit_rate")
    assert (r.value, r.k, r.n) == (1.0, 1, 1)
    r = _get(rows, "false_alarm", "relight", "scorer", "fa_rate")
    assert (r.value, r.k, r.n) == (1.0, 1, 1)
    # the other readout stays matched
    assert _get(rows, "false_alarm", "tripod", "median", "cut").value == 0.4
    assert _get(rows, "known_answer", "all", "median", "hit_rate").value == 0.5
    # no fixed-camera pair reaches the cut: the rate is 0, and the scorer still keeps its cut
    rows = _known(tmp_path, fa_from=("scorer", 2.0))
    assert _get(rows, "false_alarm", "tripod", "-", "target_fa").value == 0.0
    assert _get(rows, "false_alarm", "tripod", "scorer", "cut").value == 2.0
    r = _get(rows, "false_alarm", "tripod", "scorer", "fa_rate")
    assert (r.value, r.k, r.n) == (0.0, 0, 4)
    r = _get(rows, "known_answer", "all", "scorer", "hit_rate")  # 2 3 5 of four
    assert (r.value, r.k, r.n) == (0.75, 3, 4)
    assert _get(rows, "false_alarm", "tripod", "median", "cut").value == np.nextafter(0.4, np.inf)
    # a rate given by hand: every readout is matched, as before
    rows = _known(tmp_path, target_fa=0.25)
    assert _get(rows, "false_alarm", "tripod", "scorer", "cut").value == 1.0


def test_the_operating_readout_keeps_its_cut_in_the_diagnostic_and_the_second_reading(tmp_path):
    # t1 has no median: by the rule it is a false alarm, so the target rate is two of four.
    # The cut matched on these tripods would be 0.4; the median keeps its 0.35
    rows = _known(tmp_path, blank=[("t1", "median")], fa_from=("median", 0.35))
    assert matched_cut([math.nan, 0.2, 0.3, 0.4], 0.5) == 0.4
    r = _get(rows, "false_alarm", "tripod", "median", "cut")
    assert (r.value, r.n_no_value, r.value_valued) == (0.35, 1, 0.35)
    r = _get(rows, "false_alarm", "tripod", "median", "fa_rate")
    assert (r.value, r.k, r.n, r.n_no_value) == (0.5, 2, 4, 1)
    assert r.value_valued == pytest.approx(1 / 3)  # the diagnostic's target rate again
    r = _get(rows, "known_answer", "all", "median", "hit_rate")  # .5 .35 1.0 of four
    assert (r.value, r.k, r.n, r.value_valued) == (0.75, 3, 4, 0.75)
    # like for like: the scorer's differences -1 1 -0.5 2, two of four at or above 0.5. The
    # cut matched on them would be 1; the scorer keeps 0.5 there too
    rows = _known(tmp_path, LIKE, fa_from=("scorer", 0.5), match_also_on=KINDS)
    assert matched_cut([-1, 1, -0.5, 2], 0.5) == 1.0
    r = _get(rows, "false_alarm_like", POOLED, "scorer", "cut")
    assert (r.value, r.n_no_value, r.value_valued) == (0.5, 0, 0.5)
    r = _get(rows, "false_alarm_like", POOLED, "scorer", "fa_rate")
    assert (r.value, r.k, r.n) == (0.5, 2, 4)
    r = _get(rows, "known_answer_like", "all", "scorer", "hit_rate")  # 2 3 5 0.5 and w's 0.5
    assert (r.value, r.k, r.n) == (1.0, 5, 5)
    assert _get(rows, "false_alarm", "tripod", "scorer", "cut").value == 0.5
    assert _get(rows, "false_alarm_like", POOLED, "median", "cut").value == 0.6 - 0.4  # matched


def test_the_audit_agreement_reads_the_operating_readout_at_its_own_cut(tmp_path):
    rows = _audit(tmp_path, fa_from=("scorer", 0.5))
    # P1 0 preserved; P2 2, P3 0.5, P5 3 violated: all four right at 0.5 (P3 wrong at 1)
    r = _get(rows, "audit_agreement", "any", "scorer", "accuracy")
    assert (r.value, r.k, r.n, r.value_valued) == (1.0, 4, 4, 1.0)
    assert _get(rows, "audit_agreement", "any", "scorer", "kappa").value == 1.0
    # the median is matched as before: its cut and its agreement do not move
    assert _get(rows, "false_alarm", "tripod", "median", "cut").value == 0.4
    assert _get(rows, "audit_agreement", "any", "median", "kappa").value == pytest.approx(-1 / 3)


def test_an_operating_readout_that_is_not_reported_changes_nothing(tmp_path):
    rows = ev.evaluate(
        ev.read_scores(_scores(tmp_path)),
        answers=ev.read_answers(_answers(tmp_path)),
        readouts=["median"],
        fa_from=("scorer", 0.5),
    )
    assert _get(rows, "false_alarm", "tripod", "median", "cut").value == 0.4
    assert [r.stat for r in rows if r.readout == "scorer"] == ["operating_cut"]


def test_the_cut_row_of_the_operating_readout_is_a_constant_without_an_interval(tmp_path):
    rows = _eval2(tmp_path, _local_rows(clusters=True), fa_from=("scorer", 0.5), boot=20)
    r = _get(rows, "false_alarm", "tripod", "scorer", "cut")
    assert (r.value, r.lo, r.hi, r.n_clusters, r.boot_no_value) == (0.5, None, None, None, None)
    r = _get(rows, "false_alarm", "tripod", "scorer", "fa_rate")  # one view: the same draw
    assert (r.value, r.lo, r.hi, r.n_clusters) == (0.25, 0.25, 0.25, 1)
    r = _get(rows, "known_answer", "all", "scorer", "hit_rate")  # at 0.5 in every draw
    assert (r.value, r.lo, r.hi) == (1.0, 1.0, 1.0)
    r = _get(rows, "false_alarm", "tripod", "median", "cut")  # a matched cut has one
    assert (r.value, r.lo, r.hi, r.n_clusters) == (0.4, 0.4, 0.4, 1)
