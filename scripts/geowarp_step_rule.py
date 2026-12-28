"""Select a common checkpoint step for the three RoMa v2 fine-tuning runs.

A (run, step) qualifies when
  - absolute gates on disp_med_conf only, on the UNFILTERED probe-log negative set (flow_target
    > 0, no hole filter, 315 DEV negatives): rho-flow >= 0.9914, 1-20 px rho >= 0.9802, FP == 0.
    The probe's default selection reads every second of the 693 tuning ladder negatives
    sorted by pair id (347), of which these 315 have a moved camera (of 635 in all); FP reads
    every fourth valid edit (153 of 611). The thresholds are untrained v1's values on these
    pairs and do not apply to a --dev-full probe.
    A NaN readout on any gate negative makes the statistic NaN and fails the gate; a NaN FP fails;
  - on disp_med_top25, paired against the untrained 2.0.1 reference at the operating
    resolution: albedo floor, relight floor and rho-flow all "not worse" by
    geowarp_select.verdict (NaN fails); the paired rho-flow reads geowarp_select's own
    hole-filtered set (233 DEV negatives, of 473, the same selection); coverage is printed
    per step;
  - the checkpoint is the EMA weights (sidecar model_kind == "ema").
Every paired number is the row geowarp_select.compare prints for that run, tag and step (its own
seeding over all the run's steps, B = 3000, bootstrap seed --seed, default 0), so a step's
verdict does not depend on --min-step. Absolute rho: the Spearman over geowarp_select.rho_flow's
rows, as in probe_log.

The selected step s >= --min-step that qualifies in ALL THREE runs (one per seed; exactly three distinct runs are
required) and has the lowest three-seed mean floor score: the paired top25 albedo and
relight deltas as fractions of the reference's top25 floors, averaged (floor_score; ties go to the
later step).

--min-step is required. The reference is identified by its sidecar (romav2 2.0.1, untrained, 640), not by its tag.

--max-step is the last step of the runs: 9000 for the definitive runs, or the
last step all three seeds reached. Steps beyond it are never candidates. Its default (6000, the
length of the scouting rounds) is refused when any run has probed checkpoints beyond 6000, so a
forgotten flag cannot drop them silently; an explicit --max-step below a
run's last probed step prints one line that names the steps left out. The header line prints
the --max-step the rule ran with, so the selection record shows it.

  python scripts/geowarp_step_rule.py --runs r_s3 r_s4 r_s5 --ref-tag v201base640 --min-step 3000 \
    --max-step 9000

--out PATH (2026-11-16, fixed before any definitive checkpoint was probed) writes the selection
record as JSON: the header line as printed, the gates, the reference floors, one row per run and
step with every gate value, pass flag and score at full precision, the candidates with their mean
scores, the candidate count and the best step (null when none qualifies; NaN readings are null).
stdout is byte-identical with and without --out, the same inputs give the same file byte for
byte, and an existing file is refused before anything is read (the record is written once). The
path is reserved by an exclusive create while the rule runs, so two invocations with the same
--out cannot replace each other's record; a refused or failed run removes its reservation.
--ships RUN (one of --runs) is copied into the record as `shipped_run`: the run whose checkpoint
at the best step the metric uses (seed 3). Without it the field is null, never
guessed from the order of --runs. It changes neither the rule nor stdout.

Refuses: an existing --out file; no --min-step; not exactly three distinct runs; --min-step / --max-step not multiples of
500; no --max-step while a run has probed steps beyond the default; a reference that is not
untrained romav2 2.0.1; any run's step 500..--max-step missing (score file, sidecar); resolution
!= --res; model_kind != ema; candidate pair_ids differing from the reference's.
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

import geowarp_select as gs
import geowarp_v2_holicity_row as hrow

GATE_RHO, GATE_BAND = 0.9914, 0.9802
CONF, TOP25 = "disp_med_conf", "disp_med_top25"
DEFAULT_MAX_STEP = 6000  # the scouting rounds; the definitive runs have 9000


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--runs", nargs="+", required=True, help="three run names, one per seed")
    ap.add_argument("--ref-tag", required=True)
    ap.add_argument("--min-step", type=int, required=True)
    ap.add_argument(
        "--max-step",
        type=int,
        default=None,
        help=f"last step of the runs (default {DEFAULT_MAX_STEP}; refused when a run has probed "
        "steps beyond it)",
    )
    ap.add_argument("--res", type=int, default=640)
    ap.add_argument("--runs-root", default="runs")
    ap.add_argument("--scores-subdir", default="geowarp_v2")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument(
        "--out",
        default=None,
        help="write the selection record (JSON) here; an existing file is refused; stdout is "
        "unchanged",
    )
    ap.add_argument(
        "--ships",
        default=None,
        metavar="RUN",
        help="the run (one of --runs) whose checkpoint ships; recorded as shipped_run by --out",
    )
    a = ap.parse_args(argv)
    a.max_step_given = a.max_step is not None
    if not a.max_step_given:
        a.max_step = DEFAULT_MAX_STEP
    return a


def probed_steps(run: str, root: str, subdir: str) -> list[int]:
    """Steps of `run` that have a probe score file (the files geowarp_select.compare reads)."""
    pat = os.path.join(root, subdir, f"probe_scores_{run}_s*.csv")
    rx = re.compile(rf"probe_scores_{re.escape(run)}_s(\d+)\.csv$")
    found = (rx.search(p.replace("\\", "/")) for p in glob.glob(pat))
    return sorted(int(m.group(1)) for m in found if m)


def steps_beyond(a) -> dict[str, list[int]]:
    """{run: probed steps > --max-step}, runs without such steps left out. With the DEFAULT
    --max-step this is refused: those steps would silently never be candidates."""
    beyond = {r: [s for s in probed_steps(r, a.runs_root, a.scores_subdir) if s > a.max_step]
              for r in a.runs}  # fmt: skip
    beyond = {r: v for r, v in beyond.items() if v}
    if beyond and not a.max_step_given:
        raise SystemExit(
            f"--max-step was not passed and defaults to {a.max_step}, but probed checkpoints "
            f"exist beyond step {a.max_step} ({fmt_beyond(beyond)}); they would never be "
            "candidates. Pass --max-step explicitly: the last step of the runs (9000 for the "
            "definitive runs), or the last step all three seeds reached."
        )
    return beyond


def fmt_beyond(beyond: dict[str, list[int]]) -> str:
    return "; ".join(f"{r}: {v}" for r, v in beyond.items())


def floor_score(albedo_d: float, relight_d: float, ref_albedo: float, ref_relight: float) -> float:
    """Amendment 2026-11-14: mean of the two paired floor deltas (top25) as fractions of the
    reference's floors (median over the floor pairs). Negative = better; -0.3 = 30 % lower."""
    return (albedo_d / ref_albedo + relight_d / ref_relight) / 2


def pick_best(res: dict, runs: list[str]) -> tuple[int | None, list[int], dict[int, float]]:
    """Candidates: steps whose checkpoint passes every gate in ALL runs (seeds) with a finite
    score. Best: the lowest mean score over the runs. Returns (best or None, candidates, means)."""
    steps = sorted({s for _, s in res})
    cands, means = [], {}
    for s in steps:
        rs = [res.get((r, s)) for r in runs]
        if any(x is None or not x["ok"] for x in rs):
            continue
        sc = [float(x["score"]) for x in rs]
        if any(np.isnan(v) for v in sc):
            continue
        cands.append(s)
        means[s] = sum(sc) / len(sc)
    best = min(cands, key=lambda s: (means[s], -s)) if cands else None  # tie: the later step
    return best, cands, means


def qualify(a, oth: pd.DataFrame, row: pd.Series, ref_cov: float) -> dict:
    """Gate values and pass flags of one checkpoint; `row` is geowarp_select's table row."""
    rho, _ = hrow.abs_rho(oth, CONF)  # unfiltered set
    band, _ = hrow.abs_rho(oth, CONF, hrow.BAND)
    fp = gs.fp_rate(oth, CONF)
    r = {"rho": rho, "band": band, "fp": fp}
    r["abs_ok"] = bool(rho >= GATE_RHO and band >= GATE_BAND and fp == 0.0)  # NaN is False
    for k in ("albedo_d", "albedo_lo", "albedo_hi", "relight_d", "relight_lo", "relight_hi"):
        r[k] = row[k]
    for k in ("rho_d", "rho_lo", "rho_hi"):  # geowarp_select's hole-filtered set
        r[k] = row[k]
    pair = [gs.verdict(row, "albedo"), gs.verdict(row, "relight"), gs.verdict(row, "rho", False)]
    r["verdicts"] = "/".join(pair)
    r["pair_ok"] = all(v in ("tied", "BETTER") for v in pair)
    cov = (
        pd.to_numeric(oth["coverage_ab"], errors="coerce").median()
        if "coverage_ab" in oth
        else np.nan
    )
    r["coverage"], r["coverage_ref"] = float(cov), ref_cov
    r["ok"] = r["abs_ok"] and r["pair_ok"]
    return r


def evaluate_all(a) -> dict:
    """{(run, step): result} for every step >= --min-step; validates everything first."""
    if a.min_step % hrow.STRIDE or a.min_step < hrow.STRIDE or a.max_step % hrow.STRIDE:
        raise SystemExit(f"--min-step and --max-step must be positive multiples of {hrow.STRIDE}")
    if len(a.runs) != 3 or len(set(a.runs)) != 3:
        raise SystemExit("need exactly three distinct runs (the three definitive seeds)")
    if a.min_step > a.max_step:
        raise SystemExit("--min-step exceeds --max-step")
    a.beyond = steps_beyond(a)
    steps = list(range(hrow.STRIDE, a.max_step + 1, hrow.STRIDE))
    tags = [hrow.tag_of(r, s) for r in a.runs for s in steps]
    hrow.require_reference(a.ref_tag, a.runs_root, a.scores_subdir, a.res)
    hrow.require_tags(tags, a.runs_root, a.scores_subdir, a.res, kind="ema")
    ref = gs.load(a.ref_tag, a.runs_root, a.scores_subdir)
    ref_cov = (
        float(pd.to_numeric(ref["coverage_ab"], errors="coerce").median())
        if "coverage_ab" in ref
        else np.nan
    )
    ref_albedo = float(ref[ref.recipe == "intrinsic_albedo"][TOP25].median())
    ref_relight = float(ref[ref.recipe == "intrinsic_relight"][TOP25].median())
    if not (ref_albedo > 0 and ref_relight > 0):
        raise SystemExit(
            f"reference floors not positive: albedo {ref_albedo}, relight {ref_relight}"
        )
    a.ref_floors = (ref_albedo, ref_relight)
    out = {}
    for run in a.runs:
        tab = hrow.compare_table(run, a.runs_root, a.scores_subdir, a.ref_tag, TOP25, a.seed, steps)
        for s in steps:
            if s >= a.min_step:
                t = hrow.tag_of(run, s)
                r = qualify(a, gs.load(t, a.runs_root, a.scores_subdir), tab.loc[t], ref_cov)
                r["score"] = floor_score(r["albedo_d"], r["relight_d"], *a.ref_floors)
                out[(run, s)] = r
    return out


ROW_KEYS = ("rho", "band", "fp", "abs_ok", "albedo_d", "albedo_lo", "albedo_hi", "relight_d",
            "relight_lo", "relight_hi", "rho_d", "rho_lo", "rho_hi", "verdicts", "coverage",
            "coverage_ref", "pair_ok", "ok", "score")  # fmt: skip


def _json_value(v):
    """A reading as a JSON value: python scalars, None for NaN and infinities."""
    if isinstance(v, (bool, np.bool_)):
        return bool(v)
    if isinstance(v, (int, np.integer)):
        return int(v)
    if isinstance(v, (float, np.floating)):
        f = float(v)
        return f if np.isfinite(f) else None
    return v


def selection_record(a, header: str, res: dict, best, cands: list[int], means: dict) -> dict:
    """What main prints, as one JSON-serialisable dict (--out). No timestamp: the same inputs
    give the same record."""
    rows = [
        {"run": run, "step": s, "tag": hrow.tag_of(run, s),
         **{k: _json_value(res[(run, s)][k]) for k in ROW_KEYS}}
        for run in a.runs
        for s in sorted(s for rn, s in res if rn == run)
    ]  # fmt: skip
    return {
        "schema": "geowarp_step_rule/1",
        "header_line": header,
        "reference": a.ref_tag,
        "res": a.res,
        "min_step": a.min_step,
        "max_step": a.max_step,
        "max_step_given": bool(a.max_step_given),
        "runs": list(a.runs),
        "shipped_run": a.ships,
        "bootstrap_B": int(gs.B),
        "bootstrap_seed": a.seed,
        "gates": {
            "readout": CONF,
            "rho_min": GATE_RHO,
            "band_min": GATE_BAND,
            "fp": 0.0,
            "paired_readout": TOP25,
            "paired": "albedo, relight, rho not worse",
        },
        "reference_top25_floors": {"albedo": a.ref_floors[0], "relight": a.ref_floors[1]},
        "beyond_max_step": {r: list(v) for r, v in a.beyond.items()},
        "rows": rows,
        "candidates": [{"step": s, "mean_score": float(means[s])} for s in cands],
        "n_candidates": len(cands),
        "best_step": best,
    }


def write_record(path: str, record: dict) -> None:
    """Atomic (tmp + os.replace), LF line ends, strict JSON (allow_nan=False)."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(p.name + ".tmp")
    with tmp.open("w", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps(record, indent=1, allow_nan=False) + "\n")
    os.replace(tmp, p)


def reserve_out(path: str) -> None:
    """Exclusive create of --out before anything is read: an existing file is refused, and a
    second invocation with the same path is refused while this one runs."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    try:
        with p.open("x", encoding="utf-8"):
            pass
    except FileExistsError:
        empty = p.stat().st_size == 0
        note = " (empty: reserved by a run that is still going or was interrupted)" if empty else ""
        raise SystemExit(
            f"--out {path} exists{note}; the selection record is written once. Move it away "
            "to run the rule again."
        ) from None


def release_out(path: str) -> None:
    """Remove our own empty reservation after a refused or failed run."""
    try:
        if os.path.getsize(path) == 0:
            os.remove(path)
    except OSError:
        pass


def report(a) -> dict:
    """Run the rule, print the report, return the selection record."""
    res = evaluate_all(a)
    header = (
        f"step rule: reference {a.ref_tag}, res {a.res}, min-step {a.min_step}, "
        f"max-step {a.max_step}, runs {a.runs}, B={gs.B}, seed {a.seed}"
    )
    print(header)
    if a.beyond:
        print(f"probed steps beyond --max-step {a.max_step} are left out, not candidates: "
              f"{fmt_beyond(a.beyond)}")  # fmt: skip
    pd.set_option("display.width", 240)
    cols = ["rho", "band", "fp", "abs_ok", "albedo_d", "relight_d", "rho_d", "verdicts",
            "coverage", "coverage_ref", "pair_ok", "ok", "score"]  # fmt: skip
    for run in a.runs:
        t = pd.DataFrame({s: r for (rn, s), r in res.items() if rn == run}).T[cols]
        print(f"\n== {run} (gates on conf, unfiltered set; paired on top25, hole-filtered set; "
              "verdicts albedo/relight/rho)")  # fmt: skip
        print(t.to_string())
    best, cands, means = pick_best(res, a.runs)
    fa, fr = a.ref_floors
    print(f"\nreference top25 floors: albedo {fa:.6f}, relight {fr:.6f}; score = mean of the two "
          "paired deltas as fractions of these (negative = better)")  # fmt: skip
    for s in cands:
        print(f"  candidate {s}: mean score over {len(a.runs)} seeds {means[s]:+.4f}")
    if best is not None:
        print(f"\nBEST QUALIFYING STEP (passes every gate in all {len(a.runs)} seeds, lowest mean "
              f"score): {best}  (candidates: {cands})")  # fmt: skip
    else:
        print(f"\nNO qualifying step >= {a.min_step} in all {len(a.runs)} seeds")
    return selection_record(a, header, res, best, cands, means)


def main(argv: list[str] | None = None) -> int:
    a = parse_args(argv)
    if a.ships is not None and a.ships not in a.runs:
        raise SystemExit(f"--ships {a.ships} is not one of --runs {a.runs}")
    if a.out:
        reserve_out(a.out)
    written = False
    try:
        record = report(a)
        if a.out:
            write_record(a.out, record)
            written = True
    finally:
        if a.out and not written:
            release_out(a.out)
    if a.out:
        sys.stdout.flush()  # with merged streams (2>&1) the header stays line 1
        print(f"wrote {a.out}", file=sys.stderr)  # stderr: stdout stays byte-identical
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
