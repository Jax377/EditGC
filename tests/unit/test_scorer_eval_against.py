"""The evaluation's option for the preserved type the AUROC is read against.

A hand-made table, every number worked out by hand. Positives (type add): 5 and 1.
Twins: 0 and 2. Tripods: 3 and 4.

* against the tripods: 5 beats both, 1 beats none -> 2 / 4 = 0.5
* against the twins: 5 beats both, 1 beats 0 and loses to 2 -> 3 / 4 = 0.75
* cuts stay matched on the tripods: at a false-alarm rate of 0.5 the cut is 4 (one of
  two tripods at or above it), so the hit rate is 1 / 2 and the twins' rate 0 / 2
"""

from __future__ import annotations

import csv
from pathlib import Path

import pytest

from gconbench.scorer import evaluation as ev


def _csv(path: Path, header: list[str], rows: list[list]) -> Path:
    with path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(header)
        w.writerows(rows)
    return path


def _tables(tmp_path: Path, twin_violated: int = 0):
    scores = _csv(
        tmp_path / "scores.csv",
        ["pair_id", "scorer"],
        [["p1", 5], ["p2", 1], ["t1", 0], ["t2", 2], ["r1", 3], ["r2", 4]],
    )
    answers = _csv(
        tmp_path / "answers.csv",
        ["pair_id", "type", "size_bin", "violated"],
        [
            ["p1", "add", "2", 1],
            ["p2", "add", "2", 1],
            ["t1", "twin", "identity", twin_violated],
            ["t2", "twin", "relight", 0],
            ["r1", "tripod", "", 0],
            ["r2", "tripod", "", 0],
        ],
    )
    return ev.read_scores(scores), ev.read_answers(answers)


def _get(rows, section, subset, stat):
    hit = [r for r in rows if (r.section, r.subset, r.stat) == (section, subset, stat)]
    assert len(hit) == 1, (section, subset, stat, len(hit))
    return hit[0]


def test_default_reads_the_auroc_against_the_tripods(tmp_path):
    scores, answers = _tables(tmp_path)
    rows = ev.evaluate(scores, readouts=["scorer"], answers=answers, target_fa=0.5)
    r = _get(rows, "known_answer", "all", "auroc")
    assert r.value == 0.5 and (r.n, r.n_neg) == (2, 2)
    assert not any(" vs " in r.subset for r in rows)


def test_auroc_against_the_twins_keeps_the_matching_on_the_tripods(tmp_path):
    scores, answers = _tables(tmp_path)
    base = ev.evaluate(scores, readouts=["scorer"], answers=answers, target_fa=0.5)
    rows = ev.evaluate(
        scores, readouts=["scorer"], answers=answers, target_fa=0.5, auroc_against="twin"
    )
    for subset in ("all vs twin", "type=add vs twin", "type=add size=2 vs twin"):
        r = _get(rows, "known_answer", subset, "auroc")
        assert r.value == 0.75 and (r.n, r.n_neg) == (2, 2)
    assert not any(
        r.section == "known_answer" and r.subset == "all" and r.stat == "auroc" for r in rows
    )
    # everything that is not an AUROC is the same row as without the option
    assert [r for r in rows if r.stat != "auroc"] == [r for r in base if r.stat != "auroc"]
    assert _get(rows, "false_alarm", "tripod", "cut").value == 4.0
    hit = _get(rows, "known_answer", "all", "hit_rate")
    assert (hit.k, hit.n) == (1, 2)
    twin_fa = _get(rows, "false_alarm", "twin", "fa_rate")
    assert (twin_fa.k, twin_fa.n) == (0, 2)


def test_auroc_against_needs_a_preserved_type_of_the_table(tmp_path):
    scores, answers = _tables(tmp_path)
    with pytest.raises(ValueError, match="relight"):
        ev.evaluate(
            scores, readouts=["scorer"], answers=answers, target_fa=0.5, auroc_against="relight"
        )
    scores, answers = _tables(tmp_path, twin_violated=1)
    with pytest.raises(ValueError, match="violated"):
        ev.evaluate(
            scores, readouts=["scorer"], answers=answers, target_fa=0.5, auroc_against="twin"
        )


def test_cli_takes_the_option(tmp_path, monkeypatch):
    _tables(tmp_path)
    monkeypatch.setenv("GCONBENCH_RUNS_ROOT", str(tmp_path))
    code = ev.main(
        [
            "--scores", str(tmp_path / "scores.csv"),
            "--answers", str(tmp_path / "answers.csv"),
            "--readouts", "scorer",
            "--fa", "0.5",
            "--auroc-against", "twin",
            "--out", str(tmp_path / "out"),
        ]
    )  # fmt: skip
    assert code == 0
    with (tmp_path / "out" / "report.csv").open(newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    r = [x for x in rows if x["subset"] == "all vs twin" and x["stat"] == "auroc"]
    assert len(r) == 1 and float(r[0]["value"]) == 0.75
