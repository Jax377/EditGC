"""Compare the evaluation and floor readers with archived outputs on synthetic data.

For complete scores, compare the shared fields exactly except for rounding in the
least-squares fit. The new fields must report zero missing values."""

from __future__ import annotations

import csv
import importlib.util
import io
import json
import math
from pathlib import Path

import pytest

from gconbench.scorer import evaluation as ev
from gconbench.scorer import floors as fl

FIXTURE = Path(__file__).parent / "fixtures" / "scorer_readers_golden"
FIT_TERMS = {"slope", "intercept"}


def _same_fit(a: float, b: float) -> bool:
    # The least-squares solver rounds slightly differently across CPU architectures.
    return math.isclose(a, b, rel_tol=0, abs_tol=1e-13)


def _population():
    spec = importlib.util.spec_from_file_location(
        "scorer_golden_population", FIXTURE / "population.py"
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def golden() -> dict:
    return json.loads((FIXTURE / "golden.json").read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def now(tmp_path_factory) -> dict:
    """What the readers write today for the population of the record."""
    return _population().everything(tmp_path_factory.mktemp("golden"), ev, fl)


def _cells(text: str) -> tuple[list[str], list[dict]]:
    reader = csv.DictReader(io.StringIO(text, newline=""))
    rows = list(reader)
    return list(reader.fieldnames), rows


# Under fa_from the operating readout is read at its
# own cut, not at a cut matched on its own negatives. A declared change of the reader: in the
# call with fa_from the rows below may differ from the records made before it, and only
# they. ``golden_operating_cut.json`` pins their cells (tests at the end of this file).
OPERATING = "local_area_pct"  # the operating readout of the call fa_from_with_audit
OPERATING_STATS = ("cut", "fa_rate", "hit_rate", "accuracy", "kappa")
FA_FROM = "fa_from_with_audit"


def _operating(row: dict) -> bool:
    """A row that depends on the cut of the operating readout."""
    return row["readout"] == OPERATING and row["stat"] in OPERATING_STATS


def _operating_line(line: str) -> bool:
    """The same rows in the text report."""
    return f" {OPERATING} " in line and any(f" {s} " in line for s in OPERATING_STATS)


def _same_old_cells(before: str, after: str, skip=None) -> tuple[int, list[dict]]:
    """Compare every old cell, allowing roundoff only in fitted coefficients. The old
    columns keep their position. Rows for which ``skip`` holds are left out (their place and
    their names are still compared). Returns the number of compared cells and the new rows."""
    old_head, old = _cells(before)
    new_head, new = _cells(after)
    assert new_head[: len(old_head)] == old_head
    assert len(new) == len(old)
    n = 0
    for i, (o, w) in enumerate(zip(old, new, strict=True)):
        if skip is not None and skip(o):
            assert [w[k] for k in old_head[:4]] == [o[k] for k in old_head[:4]], (i, o, w)
            continue
        for k in old_head:
            if w[k] != o[k] and o["stat"] in FIT_TERMS and k in {"value", "lo", "hi"}:
                assert _same_fit(float(w[k]), float(o[k])), (i, k, o[k], w[k])
            else:
                assert w[k] == o[k], (i, k, o[k], w[k])
            n += 1
    return n, new


def _old_lines_are_prefixes(before: str, after: str, skip=None) -> None:
    old, new = before.splitlines(), after.splitlines()
    assert len(new) == len(old)
    for o, w in zip(old, new, strict=True):
        if skip is not None and skip(o):
            continue
        assert w.startswith(o), (o, w)


def test_the_record_was_made_before_the_rule(golden):
    made = golden["made_with"]
    assert made["readers_at_commit"] == "fd7d8fa0213d164f4b52c479315fd5d941b35fb4"
    head = golden["evaluation"]["fa_from_with_audit"]["report.csv"].splitlines()[0]
    assert head == "section,subset,readout,stat,value,source,k,n,n_neg"  # no count column yet
    head = golden["floors"]["floors.csv"].splitlines()[0]
    assert head == "head,population,subset,stat,value,lo,hi,n,n_clusters,source"


@pytest.mark.parametrize("call", ["fa_from_with_audit", "fa_fixed_against_content"])
def test_evaluation_report_keeps_every_old_field(golden, now, call):
    before, after = golden["evaluation"][call], now["evaluation"][call]
    # with fa_from the rows of the operating readout are a declared change (see _operating)
    changed = sum(map(_operating, _cells(before["report.csv"])[1])) if call == FA_FROM else 0
    n, rows = _same_old_cells(
        before["report.csv"], after["report.csv"], _operating if changed else None
    )
    assert n == 9 * (len(rows) - changed) and len(rows) > 70
    assert changed == (20 if call == FA_FROM else 0)
    _old_lines_are_prefixes(
        before["report.txt"], after["report.txt"], _operating_line if changed else None
    )
    # the new fields: 0 pairs without a value wherever a score stands behind the row
    scored = [r for r in rows if r["section"] in ("known_answer", "false_alarm", "audit_agreement")]
    assert len(scored) > 60
    for r in scored:
        if r["stat"] == "operating_cut" or (r["stat"] == "target_fa" and "fixed" in call):
            assert (r["n_no_value"], r["value_valued"]) == ("", ""), r  # a number given by hand
            continue
        assert r["n_no_value"] == "0", r
        assert r["n_neg_no_value"] == ("0" if r["stat"] == "auroc" else ""), r
        assert r["value_valued"] == r["value"], r  # the diagnostic repeats the value
    for r in rows:
        if r["readout"] == "rater":
            assert (r["n_no_value"], r["n_neg_no_value"], r["value_valued"]) == ("", "", ""), r


def test_floor_table_keeps_every_old_field(golden, now):
    before, after = golden["floors"], now["floors"]
    n, rows = _same_old_cells(before["floors.csv"], after["floors.csv"])
    assert n == 10 * len(rows) and len(rows) > 60
    _old_lines_are_prefixes(before["floors.txt"], after["floors.txt"])
    for r in rows:
        assert r["n_no_value"] == "0", r
        assert r["value_valued"] == r["value"], r


def _same_numbers(before: dict, after: dict) -> int:
    n = 0
    for k, b in before.items():
        a = after[k]
        if isinstance(b, dict):
            n += _same_numbers(b, a)
            continue
        assert type(a) is type(b), (k, a, b)
        if k in FIT_TERMS:
            assert _same_fit(a, b), (k, a, b)
        else:
            assert a == b or (isinstance(b, float) and math.isnan(a) and math.isnan(b)), (k, a, b)
        n += 1
    return n


def test_the_shared_functions_give_the_same_numbers(golden, now):
    # auroc, matched_cut and rate_at on every readout column; tripod_floor and calibration
    assert _same_numbers(golden["evaluation_functions"], now["evaluation_functions"]) == 30
    after = json.loads(json.dumps(now["floor_functions"]))  # as the record was stored
    assert _same_numbers(golden["floor_functions"], after) == 28
    floor = now["floor_functions"]["tripod_floor"]
    assert floor["w_no_value"] == 0
    for s in ("w_p50", "w_p95", "w_max"):
        assert floor[f"{s}_valued"] == floor[s]


# pooled evaluation and bootstrap intervals
#
# The evaluation got further options (several kinds for the AUROC, the columns ``local`` and
# ``cluster`` of the answers, a second set of cuts, a cluster bootstrap) and four fields at the
# end of each row. The condition: for an answers table without the new columns and a run with
# the options of before, every field that existed stays byte-identical and the new fields are
# empty. ``golden_before_intervals.json`` was written by the evaluation as it was before that
# change (the commit stands in it), for the same population.


@pytest.fixture(scope="module")
def before_intervals() -> dict:
    return json.loads((FIXTURE / "golden_before_intervals.json").read_text(encoding="utf-8"))


def test_the_second_record_was_made_before_the_intervals(before_intervals):
    made = before_intervals["made_with"]
    assert made["readers_at_commit"] == "bd2fe7c0913785bfabc4831b1b6a719d90d6ff52"
    head = before_intervals["evaluation"]["fa_from_with_audit"]["report.csv"].splitlines()[0]
    assert head == (
        "section,subset,readout,stat,value,source,k,n,n_neg,n_no_value,n_neg_no_value,value_valued"
    )


@pytest.mark.parametrize("call", ["fa_from_with_audit", "fa_fixed_against_content"])
def test_a_run_with_the_options_of_before_keeps_every_field_and_adds_empty_ones(
    before_intervals, now, call
):
    before, after = before_intervals["evaluation"][call], now["evaluation"][call]
    changed = sum(map(_operating, _cells(before["report.csv"])[1])) if call == FA_FROM else 0
    n, rows = _same_old_cells(
        before["report.csv"], after["report.csv"], _operating if changed else None
    )
    assert n == 12 * (len(rows) - changed) and len(rows) > 70
    head, _ = _cells(after["report.csv"])
    assert head[12:] == ["lo", "hi", "n_clusters", "boot_no_value"]
    for r in rows:
        assert (r["lo"], r["hi"], r["n_clusters"], r["boot_no_value"]) == ("", "", "", ""), r
    # no interval is written, so the text report is the same text
    old_lines, new_lines = before["report.txt"].splitlines(), after["report.txt"].splitlines()
    assert len(new_lines) == len(old_lines)
    for o, w in zip(old_lines, new_lines, strict=True):
        assert w == o or (changed and _operating_line(o)), (o, w)
    # and no row of the new subsets or sections appears
    assert {r["section"] for r in rows} <= {
        "known_answer", "false_alarm", "audit_agreement", "rater", "anchoring", "editor_change"
    }  # fmt: skip
    known = [r for r in rows if r["section"] == "known_answer"]
    assert not any(r["subset"].split(" vs ")[0] in ("local", "whole") for r in known)


# the operating readout at its own cut (B2, 2026-11-27)
#
# The OLD record of the call with fa_from is ``golden_before_intervals.json`` (the reader at
# bd2fe7c, which matched a cut for the operating readout too). The NEW record
# ``golden_operating_cut.json`` was written by the reader with the change, for the same
# population.


@pytest.fixture(scope="module")
def operating_cut() -> dict:
    return json.loads((FIXTURE / "golden_operating_cut.json").read_text(encoding="utf-8"))


def test_the_reader_writes_the_new_record_of_the_call_with_fa_from(operating_cut, now):
    assert operating_cut["made_with"]["old_record"] == "golden_before_intervals.json"
    want, got = operating_cut["evaluation"][FA_FROM], now["evaluation"][FA_FROM]
    assert got["report.csv"] == want["report.csv"]
    assert got["report.txt"] == want["report.txt"]


def test_only_the_cells_of_the_operating_readout_differ_from_the_old_record(
    before_intervals, operating_cut
):
    old_head, old = _cells(before_intervals["evaluation"][FA_FROM]["report.csv"])
    new_head, new = _cells(operating_cut["evaluation"][FA_FROM]["report.csv"])
    assert new_head[: len(old_head)] == old_head and len(new) == len(old)
    differ: dict[tuple, set] = {}
    for o, w in zip(old, new, strict=True):
        cols = {k for k in old_head if o[k] != w[k]}
        if cols:
            differ[(o["section"], o["subset"], o["stat"])] = cols
            assert _operating(o), (o, w)  # no other row moves
            assert cols <= {"value", "k", "value_valued"}, (o, cols)
    # what moved: the cut itself, the hit rates between the two cuts, the audit agreement
    assert differ[("false_alarm", "tripod", "cut")] == {"value", "value_valued"}
    cut = next(
        r for r in new if (r["subset"], r["readout"], r["stat"]) == ("tripod", OPERATING, "cut")
    )
    operating = next(r for r in new if r["stat"] == "operating_cut")
    assert cut["value"] == cut["value_valued"] == operating["value"] == "0.5"
    assert {k[0] for k in differ} == {"false_alarm", "known_answer", "audit_agreement"}
    assert {k[2] for k in differ} == {"cut", "hit_rate", "accuracy", "kappa"}
    assert len(differ) == 12
    # the false-alarm rate of the operating readout on the fixed-camera pairs is the target
    # rate at either cut, so its cells did not move
    target = next(r for r in new if r["stat"] == "target_fa")
    rate = next(
        r for r in new if (r["subset"], r["readout"], r["stat"]) == ("tripod", OPERATING, "fa_rate")
    )
    assert rate["value"] == target["value"] and ("false_alarm", "tripod", "fa_rate") not in differ
    # every other readout, every AUROC and every rater row is the old cell
    same = [o for o, w in zip(old, new, strict=True) if all(o[k] == w[k] for k in old_head)]
    assert len(same) == len(old) - 12
    assert all(o in same for o in old if o["readout"] != OPERATING or o["stat"] == "auroc")
