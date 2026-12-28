"""Round rule (rebuilt v2 objective vs v1robust), read at step 6000.

Per run (3 seeds per arm), the paired delta against the untrained 2.0.1 reference at 640
comes from geowarp_select.compare (B = 3000, bootstrap seed 0, so every number equals
`geowarp_select.py --run RUN --scores-subdir geowarp_v2 --ref-tag REF --statistic STAT`)
on both readouts: DEV albedo floor, DEV relight floor, and the HoliCity rho-flow point
estimate (flow_target > 0, no hole filter) from the rows geowarp_v2_holicity_row.py saved.
Separation is the 2026-10-16 3-vs-3 rule: rebuilt BETTER when all three of its
deltas beat all three v1robust deltas, WORSE when all three lose, else tied. Decision:
rebuilt adopted unless v1robust is BETTER on any axis. Bootstrap seeds after the first
(default 0 1 2) are quoted for CI stability only; point deltas do not depend on them.

  python scripts/geowarp_round_rule.py --rebuilt a_s0 a_s1 a_s2 --v1robust v_s0 v_s1 v_s2 \\
      --ref-tag v201base640

Refuses: not exactly 3 distinct runs per arm; any (run, step 500..--step) score file,
sidecar or HoliCity row missing; any resolution other than --res; a model_kind other than
ema at any run and step; a reference whose sidecar is not untrained romav2 2.0.1 (use
v201base640, not v2base640 which is 2.0.0); a run whose objective (sidecar, else the
checkpoint's recipe) is not v2 under --rebuilt / v1robust under --v1robust; a saved
HoliCity row whose res, model_kind or checkpoint identity differs from the DEV sidecar;
candidate pair_ids that differ from the reference's; a NaN gated delta.
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

import geowarp_select as gs
import geowarp_v2_holicity_row as hrow

AXES = ("albedo", "relight", "holicity_rho")
LOWER_BETTER = {"albedo": True, "relight": True, "holicity_rho": False}


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--rebuilt", nargs="+", required=True, help="3 run names, one per seed")
    ap.add_argument("--v1robust", nargs="+", required=True, help="3 run names, one per seed")
    ap.add_argument("--ref-tag", required=True, help="untrained 2.0.1 tag at --res")
    ap.add_argument("--step", type=int, default=6000)
    ap.add_argument("--res", type=int, default=640)
    ap.add_argument("--runs-root", default="runs")
    ap.add_argument("--scores-subdir", default="geowarp_v2")
    ap.add_argument("--holicity-rows", default=None)
    ap.add_argument("--boot-seeds", type=int, nargs="+", default=[0, 1, 2])
    return ap.parse_args(argv)


def separation(rebuilt, v1robust, lower_better: bool) -> str:
    """3-vs-3: strict, all three beat / lose to all three."""
    s = -1.0 if lower_better else 1.0
    a, b = [s * x for x in rebuilt], [s * x for x in v1robust]
    if min(a) > max(b):
        return "rebuilt BETTER"
    if max(a) < min(b):
        return "v1robust BETTER"
    return "tied"


def grid(a) -> list[int]:
    return list(range(hrow.STRIDE, a.step + 1, hrow.STRIDE))


def check_inputs(a, rows_path: str) -> None:
    runs = a.rebuilt + a.v1robust
    if len(a.rebuilt) != 3 or len(a.v1robust) != 3 or len(set(runs)) != 6:
        raise SystemExit("need exactly 3 distinct runs (seeds) per arm for the 3-vs-3 rule")
    if a.step % hrow.STRIDE:
        raise SystemExit(f"--step must be a multiple of {hrow.STRIDE}")
    tags = [hrow.tag_of(r, s) for r in runs for s in grid(a)]
    hrow.require_reference(a.ref_tag, a.runs_root, a.scores_subdir, a.res)
    hrow.require_tags(tags, a.runs_root, a.scores_subdir, a.res, kind="ema")
    for arm, want in ((a.rebuilt, "v2"), (a.v1robust, "v1robust")):
        for r in arm:
            got = hrow.objective_of(hrow.tag_of(r, a.step), a.runs_root, a.scores_subdir)
            if got != want:
                raise SystemExit(f"{r}: objective {got!r}, expected {want!r} for this arm")
    for t in [a.ref_tag, *(hrow.tag_of(r, a.step) for r in runs)]:
        meta = hrow.read_meta(t, a.runs_root, a.scores_subdir)
        for col in hrow.READOUTS:
            hrow.check_row(hrow.read_row(rows_path, t, col), meta, a.res)


_CACHE: dict = {}


def table(a, run: str, stat: str, seed: int) -> pd.DataFrame:
    key = (run, stat, seed, a.step, a.ref_tag, a.runs_root, a.scores_subdir)
    if key not in _CACHE:
        _CACHE[key] = _table(a, run, stat, seed)
    return _CACHE[key]


def _table(a, run: str, stat: str, seed: int) -> pd.DataFrame:
    return hrow.compare_table(run, a.runs_root, a.scores_subdir, a.ref_tag, stat, seed, grid(a))


def main(argv: list[str] | None = None) -> int:
    a = parse_args(argv)
    rows_path = a.holicity_rows or os.path.join(a.runs_root, a.scores_subdir, hrow.ROW_FILE)
    check_inputs(a, rows_path)
    arms = {"rebuilt": a.rebuilt, "v1robust": a.v1robust}
    pd.set_option("display.width", 220)
    verdicts, points = [], {}
    print(f"round rule at step {a.step}, reference {a.ref_tag}, res {a.res}, B={gs.B}\n")
    for stat in hrow.READOUTS:
        ref_h = hrow.read_row(rows_path, a.ref_tag, stat)
        d = {ax: {} for ax in AXES}
        for arm, runs in arms.items():
            for ax in AXES:
                d[ax][arm] = []
            for run in runs:
                tag = hrow.tag_of(run, a.step)
                tabs = {s: table(a, run, stat, s) for s in a.boot_seeds}
                row = tabs[a.boot_seeds[0]].loc[tag]
                h = hrow.read_row(rows_path, tag, stat)
                d["albedo"][arm].append(row.albedo_d)
                d["relight"][arm].append(row.relight_d)
                d["holicity_rho"][arm].append(float(h.rho_flow - ref_h.rho_flow))
                points[(stat, arm, run)] = (row, h, ref_h, tabs, tag)
        print(
            f"== {stat}: delta vs {a.ref_tag} (floors: negative = better; rho: positive = better)"
        )
        for ax in AXES:
            vals = d[ax]["rebuilt"] + d[ax]["v1robust"]
            if any(np.isnan(v) for v in vals):
                raise SystemExit(f"{stat} {ax}: NaN delta, cannot decide")
            sep = separation(d[ax]["rebuilt"], d[ax]["v1robust"], LOWER_BETTER[ax])
            verdicts.append((stat, ax, sep))
            f = lambda xs: " ".join(f"{x:+.6f}" for x in xs)  # noqa: E731
            print(
                f"  {ax:13s} rebuilt {f(d[ax]['rebuilt'])} | v1robust {f(d[ax]['v1robust'])}  {sep}"
            )
    print(f"\n== reported, not gated (step {a.step})")
    for (stat, arm, run), (row, h, ref_h, tabs, tag) in points.items():
        cov = gs.load(tag, a.runs_root, a.scores_subdir)
        cov = (
            pd.to_numeric(cov["coverage_ab"], errors="coerce").median()
            if "coverage_ab" in cov
            else np.nan
        )
        stab = "; ".join(
            f"s{s}: alb {gs.verdict(t.loc[tag], 'albedo')} rel {gs.verdict(t.loc[tag], 'relight')}"
            for s, t in tabs.items()
        )
        print(
            f"  {stat:14s} {arm:8s} {run}: dev rho_d {row.rho_d:+.6f} rho_le20_hf_d {row.rho_le20_hf_d:+.6f} "
            f"fp {row.fp_rate} coverage_med {cov:.4f} | holicity 1-20px d "
            f"{h.rho_flow_20px - ref_h.rho_flow_20px:+.6f} anchor_med {h.anchor_med:.6f} "
            f"p95 {h.anchor_p95:.6f} | CI [{stab}]"
        )
    print("  not in the score files, not printed: illum_rho, F1 calibration")
    print("\n== trajectory (albedo_d / relight_d at every step, first boot seed)")
    for stat in hrow.READOUTS:
        for arm, runs in arms.items():
            for run in runs:
                t = table(a, run, stat, a.boot_seeds[0])
                print(f"  {stat} {arm} {run}")
                print(t[["albedo_d", "relight_d", "rho_d", "fp_rate"]].round(6).to_string())
    worse = [f"{s}/{ax}" for s, ax, sep in verdicts if sep == "v1robust BETTER"]
    print("\nDECISION: rebuilt adopted unless v1robust BETTER on any axis")
    if worse:
        print(f"-> v1robust BETTER on {worse}: rebuilt NOT adopted")
    else:
        print("-> v1robust is BETTER on no axis: rebuilt adopted")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
