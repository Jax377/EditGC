"""False-alarm rates, displacement floors and area calibration.

The score tables from ``scripts/scorer_eval_tracer.py`` give three checks.

* false-alarm rate on real tripod relights: the share of fixed-camera pairs whose local
  violated area is at or above the cut (0.5 % of the frame, the smallest held-out paste),
  with the distribution of that area;
* floor of the whole-picture move w: its distribution on the same fixed-camera pairs,
  where nothing moved;
* area calibration on constructed pairs: the least-squares line of the reported local
  area on the true violated area (``target_area_pct``) over the local-violation
  positives, as slope and intercept, with the median of reported / true beside it.

Intervals resample clusters with replacement (percentile, 2.5 to 97.5). The cluster is
the scene unless a cluster map is given: the Multi-Illumination test slice everett is
resampled by the ``view`` level of ``configs/multilum_everett_groups.json``,
passed with ``--clusters NAME=FILE``.

Every row names the file it was computed from. A mean over heads carries no interval.

The whole-picture move w is missing when the fit is unusable. As in the
editor tables, every pair enters the floor. A missing value counts as
larger than every value. A percentile that falls on such a pair has no value, the maximum
has none as soon as one pair has none, and an end of an interval that falls on draws
without a value has none (inside a draw the pair counts the same way). ``n_no_value`` is
the number of pairs without a value behind the row (also when it is 0) and
``value_valued`` the diagnostic: the same number over the pairs with a value only. The
local area is never missing, so its rows and the calibration rows read 0 there; a table
with a row whose reported local area is empty or not finite is a broken input and raises
a ValueError that names the population and the number of such rows (a positive without a
TARGET area, or with a target of 0 or less, is left out of the calibration as before). On
the mean over heads the count is the largest among the heads.

Usage (relative paths are under the runs root)::

    python -m gconbench.scorer.floors --heads scorer/final_s0 scorer/final_s1 scorer/final_s2 \
        --out scorer/final_floors
    python -m gconbench.scorer.floors --heads scorer/final_s0 --out scorer/final_floors \
        --tripods everett=eval_everett/tripod_scores.csv \
        --clusters everett=configs/multilum_everett_groups.json
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path

import numpy as np

from gconbench.scorer.evaluation import rate_at
from gconbench.scorer.paths import runs_path

FA_AREA_PCT = 0.5  # the cut of scripts/scorer_eval_tracer.py: the smallest held-out paste
BOOT = 3000
SEED = 0
TRIPODS = {"dev_tripods": "eval_multilum/tripod_scores.csv"}
CALIBRATION = {
    "hypersim_dev": "eval/heldout_scores.csv",
    "multilum_dev": "eval_multilum/heldout_scores.csv",
}
W_STATS = ("w_p50", "w_p95", "w_max")  # the numbers that a pair without w takes part in
TRIPOD_STATS = ("fa_rate", "area_p50", "area_p95", "area_max", *W_STATS)
CALIBRATION_STATS = ("slope", "intercept", "ratio_p50")
FIELDS = (
    *("head", "population", "subset", "stat", "value", "lo", "hi", "n", "n_clusters", "source"),
    *("n_no_value", "value_valued"),  # pairs without a value: new fields stand at the end
)
Row = dict


def _num(x) -> float:
    """A cell as float; an empty cell (the tables write '' for a missing number) is NaN."""
    if x is None or x == "":
        return float("nan")
    return float(x)


def _q(a: np.ndarray, q: float) -> float:
    """The quantile ``q`` (linear between two neighbours) of numbers that may hold +inf for
    "beyond every value" (a pair without a value, a draw without one).

    The convention of ``percentile_ext`` in scripts/geowarp_editor_tables.py: between a
    value and "beyond every value" the result is beyond every value (inf), exactly on a
    number it is that number, between -inf and +inf it is undefined (NaN). With finite
    numbers only it is ``numpy.quantile``.
    """
    if len(a) == 0:
        return float("nan")
    if np.isfinite(a).all():
        return float(np.quantile(a, q))
    x = np.sort(np.asarray(a, dtype=np.float64))
    pos = q * (len(x) - 1)
    i = math.floor(pos)
    frac = pos - i
    lo = float(x[i])
    if frac == 0 or i + 1 >= len(x):
        return lo
    hi = float(x[i + 1])
    if math.isfinite(lo) and math.isfinite(hi):
        return lo + frac * (hi - lo)
    if lo == hi:
        return lo
    if math.isinf(lo) and math.isinf(hi):
        return float("nan")
    return lo if math.isinf(lo) else hi


def _reported(x):
    """A number as it is reported: "beyond every value" (inf) has no value (NaN)."""
    return float("nan") if isinstance(x, float) and math.isinf(x) else x


def read_rows(path: Path | str) -> list[Row]:
    with Path(path).open(newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


# ------------------------------------------------------------------------------ floors


def _need_area(area: np.ndarray, n_rows: int, population: str) -> None:
    """The local area is never missing (readout.local_area; the metric raises otherwise),
    and the rule for pairs without a value rests on that. A table with a row whose reported
    area is not a finite number is a broken input: stop, never drop the row."""
    bad = int((~np.isfinite(area)).sum())
    if bad:
        raise ValueError(
            f"{population}: {bad} of {n_rows} rows have no local area (local_area_pct is "
            "empty or not finite); the local area is never missing, so the table is broken"
        )


def _tripod_arrays(
    rows: Sequence[Mapping], population: str = "fixed-camera pairs"
) -> tuple[np.ndarray, np.ndarray]:
    """(local area, whole-picture move) per row. A row without a local area is an error;
    a row without w stays in as NaN (a pair without a value)."""
    area = np.asarray([_num(r["local_area_pct"]) for r in rows], dtype=np.float64)
    w = np.asarray([_num(r["whole_picture_move_refpx"]) for r in rows], dtype=np.float64)
    _need_area(area, len(rows), population)
    return area, w


def _tripod_stats(area: np.ndarray, w: np.ndarray, cut: float) -> dict:
    """The numbers of one population or of one bootstrap draw. The w numbers run over all
    pairs; a pair without w is +inf, so a number that falls on it is +inf ("beyond every
    value"), which ``_reported`` turns into "no value" where a number is written. Every
    area is a finite number (``_tripod_arrays`` stops otherwise)."""
    has_w = np.isfinite(w)
    valued, w = w[has_w], np.where(has_w, w, np.inf)
    return {
        "n": len(area),
        "fa_k": int((area >= cut).sum()),
        "fa_rate": rate_at(area, cut),
        "area_p50": _q(area, 0.5),
        "area_p95": _q(area, 0.95),
        "area_max": float(area.max()) if len(area) else float("nan"),
        "w_n": len(w),
        "w_p50": _q(w, 0.5),
        "w_p95": _q(w, 0.95),
        "w_max": float(w.max()) if len(w) else float("nan"),
        "w_no_value": len(w) - len(valued),
        "w_p50_valued": _q(valued, 0.5),
        "w_p95_valued": _q(valued, 0.95),
        "w_max_valued": float(valued.max()) if len(valued) else float("nan"),
    }


def tripod_floor(
    rows: Sequence[Mapping], cut: float = FA_AREA_PCT, population: str = "fixed-camera pairs"
) -> dict:
    """False alarms and the floor of w on fixed-camera pairs (nothing moved in them).

    The floor of w runs over all ``w_n`` pairs; ``w_no_value`` of them have no w and count
    as larger than every value, so a percentile that falls on one of them, and the maximum
    as soon as there is one, has no value (NaN). ``w_*_valued``: the same numbers over the
    pairs with a w, the diagnostic. A row without a local area raises a ValueError that
    names ``population``.
    """
    stats = _tripod_stats(*_tripod_arrays(rows, population), cut)
    return {k: _reported(v) for k, v in stats.items()}


def _counts(full: Mapping, stat: str) -> tuple[int, int, float]:
    """(pairs, pairs without a value, the number over the pairs with a value) behind one
    number of a stats dict. Only the w numbers can meet a pair without a value: a missing
    local area never gets here (``_need_area`` stops the reader), so the 0 is a fact."""
    if stat in W_STATS:
        return full["w_n"], full["w_no_value"], full[f"{stat}_valued"]
    return full["n"], 0, full[stat]


def _calibration_arrays(
    rows: Sequence[Mapping], violation: str | None, population: str = "constructed pairs"
) -> tuple[np.ndarray, np.ndarray]:
    """(true, reported) area in percent, one entry per row; NaN where the row is not a
    local-violation positive (of ``violation``, if given) with a true area above 0.

    A positive without a true area (no target, or a target of 0 or less) is left out. A
    positive of any type without a REPORTED area is an error of the table."""
    positives = [r for r in rows if r["violation"]]
    reported = np.asarray([_num(r["local_area_pct"]) for r in positives], dtype=np.float64)
    _need_area(reported, len(positives), f"{population}, local-violation positives")
    true = np.full(len(rows), np.nan)
    got = np.full(len(rows), np.nan)
    for i, r in enumerate(rows):
        if not r["violation"] or (violation is not None and r["violation"] != violation):
            continue
        t, g = _num(r["target_area_pct"]), _num(r["local_area_pct"])
        if np.isfinite(t) and t > 0:
            true[i], got[i] = t, g
    return true, got


def _calibration_stats(true: np.ndarray, got: np.ndarray) -> dict:
    keep = np.isfinite(true)
    true, got = true[keep], got[keep]
    out = {"n": len(true), "slope": float("nan"), "intercept": float("nan")}
    out["ratio_p50"] = float(np.median(got / true)) if len(true) else float("nan")
    if len(true) >= 3 and np.ptp(true) > 0:
        slope, intercept = np.polyfit(true, got, 1)
        out["slope"], out["intercept"] = float(slope), float(intercept)
    return out


def calibration(
    rows: Sequence[Mapping], violation: str | None = None, population: str = "constructed pairs"
) -> dict:
    """Reported local area against the true violated area on constructed positives.

    Least squares with an intercept: reported = intercept + slope * true. A perfectly
    calibrated head has slope 1 and intercept 0. No slope with fewer than three pairs
    or when every pair has the same true area. A positive without a reported area raises
    a ValueError that names ``population``.
    """
    return _calibration_stats(*_calibration_arrays(rows, violation, population))


# --------------------------------------------------------------------------- bootstrap


def read_clusters(path: Path | str, level: str = "view") -> dict[str, str]:
    """Scene -> cluster of one level of a groups file (configs/multilum_everett_groups.json)."""
    scenes = json.loads(Path(path).read_text(encoding="utf-8"))["scenes"]
    return {s: v[level] for s, v in scenes.items()}


def cluster_rows(rows: Sequence[Mapping], clusters: Mapping[str, str] | None = None) -> list[list]:
    """The rows grouped by cluster: the scene, or the scene's entry in ``clusters``."""
    groups: dict[str, list] = {}
    for r in rows:
        s = r["scene"]
        if clusters is not None and s not in clusters:
            raise ValueError(f"scene {s!r} has no cluster in the cluster map")
        groups.setdefault(s if clusters is None else clusters[s], []).append(r)
    return [groups[k] for k in sorted(groups)]


def _percentiles(draws: Sequence[float]) -> tuple[float, float]:
    """The ends (2.5, 97.5) of the draws. An undefined draw (NaN: a slope with too few
    points) is left out as before. A draw "beyond every value" (+inf: a w number that fell
    on a pair without w) stays in, and an end that falls on such draws has no value."""
    d = np.asarray(draws, dtype=np.float64)
    d = d[~np.isnan(d)]
    if len(d) == 0:
        return float("nan"), float("nan")
    return _reported(_q(d, 0.025)), _reported(_q(d, 0.975))


def cluster_interval(
    rows: Sequence[Mapping],
    stat: Callable[[list], float],
    clusters: Mapping[str, str] | None = None,
    b: int = BOOT,
    seed: int = SEED,
) -> tuple[float, float]:
    """Percentile interval (2.5, 97.5) of ``stat`` under resampling whole clusters.

    A draw for which ``stat`` returns NaN is left out. ``tripod_floor`` reports a w number
    without a value as NaN, so for the w numbers of a population with pairs without w use
    the table (``floor_table``), which counts such a draw as beyond every value.
    """
    groups = cluster_rows(rows, clusters)
    if not groups or b <= 0:
        return float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    draws = []
    for _ in range(b):
        pick = rng.integers(0, len(groups), size=len(groups))
        draws.append(stat([r for i in pick for r in groups[i]]))
    return _percentiles(draws)


def _array_intervals(
    rows: Sequence[Mapping],
    arrays: tuple[np.ndarray, ...],
    stats: Callable[..., dict],
    names: Sequence[str],
    clusters: Mapping[str, str] | None,
    b: int,
    seed: int,
) -> tuple[dict[str, tuple[float, float]], int]:
    """cluster_interval for several numbers at once, on per-row arrays: the same draws
    (same generator, same order of clusters), each draw read once for all ``names``."""
    index = [{"scene": r["scene"], "i": i} for i, r in enumerate(rows)]
    groups = [np.asarray([r["i"] for r in g]) for g in cluster_rows(index, clusters)]
    nan = (float("nan"), float("nan"))
    if not groups or b <= 0:
        return dict.fromkeys(names, nan), len(groups)
    rng = np.random.default_rng(seed)
    draws: dict[str, list[float]] = {s: [] for s in names}
    for _ in range(b):
        pick = rng.integers(0, len(groups), size=len(groups))
        idx = np.concatenate([groups[i] for i in pick])
        got = stats(*(a[idx] for a in arrays))
        for s in names:
            draws[s].append(got[s])
    return {s: _percentiles(draws[s]) for s in names}, len(groups)


# ------------------------------------------------------------------------------- table


def _rows_of(head, population, subset, names, rows, arrays, stats, clusters, b, seed, source):
    full = stats(*arrays)
    ci, groups = _array_intervals(rows, arrays, stats, names, clusters, b, seed)
    out = []
    for s in names:
        n, n_no_value, valued = _counts(full, s)
        out.append(
            dict(
                head=head,
                population=population,
                subset=subset,
                stat=s,
                value=_reported(full[s]),
                lo=ci[s][0],
                hi=ci[s][1],
                n=n,
                n_clusters=groups,
                source=source,
                n_no_value=n_no_value,
                value_valued=valued,
            )
        )
    return out


def floor_table(
    heads: Sequence[Path | str],
    cut: float = FA_AREA_PCT,
    b: int = BOOT,
    seed: int = SEED,
    tripods: Mapping[str, str] | None = None,
    clusters: Mapping[str, Mapping[str, str]] | None = None,
) -> list[Row]:
    """One row per head, population and number, then the mean over the heads.

    ``tripods`` adds fixed-camera score tables (name -> path under each head directory)
    to the DEV tripods; ``clusters`` gives a population its cluster map (name -> scene ->
    cluster), otherwise the scene is the cluster.
    """
    clusters = clusters or {}
    out: list[Row] = []
    for h in map(Path, heads):
        for pop, sub in {**TRIPODS, **(tripods or {})}.items():
            rows = read_rows(h / sub)
            out += _rows_of(
                h.name,
                pop,
                "all",
                TRIPOD_STATS,
                rows,
                _tripod_arrays(rows, f"{pop} ({h / sub})"),
                lambda area, w: _tripod_stats(area, w, cut),
                clusters.get(pop),
                b,
                seed,
                str(h / sub),
            )
        for pop, sub in CALIBRATION.items():
            rows = read_rows(h / sub)
            types = sorted({r["violation"] for r in rows if r["violation"]})
            for subset, v in [("all local violations", None)] + [(t, t) for t in types]:
                out += _rows_of(
                    h.name,
                    pop,
                    subset,
                    CALIBRATION_STATS,
                    rows,
                    _calibration_arrays(rows, v, f"{pop} ({h / sub})"),
                    _calibration_stats,
                    clusters.get(pop),
                    b,
                    seed,
                    str(h / sub),
                )
    if len(heads) > 1:
        keys: dict[tuple, list[Row]] = {}
        for r in out:
            keys.setdefault((r["population"], r["subset"], r["stat"]), []).append(r)
        for (pop, subset, s), rs in keys.items():
            out.append(
                dict(
                    head=f"mean of {len(rs)} heads",
                    population=pop,
                    subset=subset,
                    stat=s,
                    value=float(np.mean([r["value"] for r in rs])),
                    lo=None,
                    hi=None,
                    n=rs[0]["n"],
                    n_clusters=rs[0]["n_clusters"],
                    source="; ".join(r["source"] for r in rs),
                    n_no_value=max(r["n_no_value"] for r in rs),
                    value_valued=float(np.mean([r["value_valued"] for r in rs])),
                )
            )
    return out


def _fmt(x) -> str:
    return "" if x is None else (f"{x:.4f}" if isinstance(x, float) else str(x))


def text_table(rows: Sequence[Row]) -> str:
    lines = [
        f"{'head':<34} {'population':<14} {'subset':<22} {'stat':<10} "
        f"{'value':>9} {'lo':>9} {'hi':>9} {'n':>6} {'clusters':>8}"
        f" {'no_value':>8} {'valued':>9}"  # appended: the old line is the start of the new
    ]
    for r in rows:
        lines.append(
            f"{r['head']:<34} {r['population']:<14} {r['subset']:<22} {r['stat']:<10} "
            f"{_fmt(r['value']):>9} {_fmt(r['lo']):>9} {_fmt(r['hi']):>9} "
            f"{r['n']:>6} {r['n_clusters']:>8}"
            f" {r['n_no_value']:>8} {_fmt(r['value_valued']):>9}"
        )
    return "\n".join(lines) + "\n"


def _pairs(items: Sequence[str] | None, what: str) -> dict[str, str]:
    out = {}
    for it in items or []:
        name, sep, value = it.partition("=")
        if not sep or not name or not value:
            raise SystemExit(f"{what} takes NAME=VALUE, got {it!r}")
        out[name] = value
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--heads", nargs="+", required=True, help="head directories")
    ap.add_argument("--out", required=True)
    ap.add_argument("--cut", type=float, default=FA_AREA_PCT, help="false-alarm cut, percent")
    ap.add_argument("--boot", type=int, default=BOOT)
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument(
        "--tripods",
        nargs="*",
        help="further fixed-camera score tables, NAME=PATH under each head directory",
    )
    ap.add_argument(
        "--clusters", nargs="*", help="cluster file of a population, NAME=FILE (a groups json)"
    )
    ap.add_argument("--cluster-level", default="view")
    a = ap.parse_args(argv)
    clusters = {
        n: read_clusters(p, a.cluster_level) for n, p in _pairs(a.clusters, "--clusters").items()
    }
    rows = floor_table(
        [runs_path(h) for h in a.heads],
        a.cut,
        a.boot,
        a.seed,
        _pairs(a.tripods, "--tripods"),
        clusters,
    )
    out = runs_path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    with (out / "floors.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(rows)
    txt = text_table(rows)
    (out / "floors.txt").write_text(txt, encoding="utf-8")
    print(txt)
    return 0


if __name__ == "__main__":
    sys.exit(main())
