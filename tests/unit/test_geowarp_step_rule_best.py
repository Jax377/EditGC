"""Step rule, amendment 2026-11-14: among the steps that pass every gate in all three
seeds, the BEST one ships, i.e. the lowest three-seed mean of the floor score (albedo and relight
paired deltas on top25 as fractions of the reference floors, averaged). Pure selection logic on a
synthetic result dict, CPU only.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))

import geowarp_step_rule as sr

RUNS = ["r3", "r4", "r5"]


def _res(scores: dict[int, list[float]], fail: set[tuple[str, int]] = frozenset()) -> dict:
    """{(run, step): {"ok", "score"}} with per-run scores in RUNS order."""
    out = {}
    for s, per_run in scores.items():
        for r, sc in zip(RUNS, per_run, strict=True):
            out[(r, s)] = {"ok": (r, s) not in fail, "score": sc}
    return out


def test_floor_score_is_mean_relative_delta():
    assert sr.floor_score(-0.0002, -0.00005, 0.0004, 0.0001) == -0.5


def test_best_not_earliest():
    res = _res({3000: [-0.1, -0.1, -0.1], 3500: [-0.3, -0.2, -0.4], 4000: [-0.2, -0.2, -0.2]})
    best, cands, means = sr.pick_best(res, RUNS)
    assert cands == [3000, 3500, 4000]
    assert best == 3500
    assert abs(means[3500] - (-0.3)) < 1e-12


def test_last_step_can_win():
    res = _res({5500: [-0.2, -0.2, -0.2], 6000: [-0.25, -0.25, -0.25]})
    assert sr.pick_best(res, RUNS)[0] == 6000


def test_step_failing_in_one_seed_is_not_a_candidate():
    res = _res({3000: [-0.1, -0.1, -0.1], 3500: [-0.9, -0.9, -0.9]}, fail={("r4", 3500)})
    best, cands, _ = sr.pick_best(res, RUNS)
    assert cands == [3000]
    assert best == 3000


def test_no_candidate_gives_none():
    res = _res({3000: [-0.1, -0.1, -0.1]}, fail={("r5", 3000)})
    assert sr.pick_best(res, RUNS)[0] is None


def test_nan_score_is_not_a_candidate():
    res = _res({3000: [-0.1, -0.1, -0.1], 3500: [float("nan"), -0.9, -0.9]})
    assert sr.pick_best(res, RUNS)[1] == [3000]
