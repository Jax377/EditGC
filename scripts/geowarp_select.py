"""Compare checkpoints with a paired bootstrap over the same development pairs.

The early runs used the 95th percentile of ``disp_med_top25`` on the albedo
pairs. The confidence intervals of these estimates overlapped across checkpoints.
Here each bootstrap draw uses the same pair indices for both checkpoints.
The selection rule in geowarp_step_rule.py uses the resulting paired differences
against a reference checkpoint.

  python scripts/geowarp_select.py --run geowarp_r2 --ref 8000
  python scripts/geowarp_select.py --run geowarp_r3 --extra geowarp_r2_s008000
  python scripts/geowarp_select.py --run geowarp_b_pilot --scores-subdir geowarp_v2 --ref-tag v2base560

--ref-tag TAG makes probe_scores_<TAG>.csv (from --scores-subdir) the reference, so a
base model row can be the reference and every step of --run is a candidate. Without
it the reference is --ref or the run's last step. A candidate equal to the reference
(a step of --run named by --ref-tag, or an --extra tag) is dropped with a notice before
any bootstrap draw, so the other candidates' numbers do not move.

Axes. rho is the Spearman rho-flow over the negatives with flow_target > 0 after the
hole filter (hole_frac_base <= 0.05). rho_le20_hf is the same set restricted to
warp_magnitude <= 20 px, so it includes the 0.5 px rung; it is printed, not gated. It is
NOT probe_log's rho_flow_20px, which applies no hole filter (on the DEV ladder 208
negatives there vs 152 here); likewise probe_log's rho_flow uses 315 negatives, rho
here 233.

Pairing. Every axis is bootstrapped on the pair_ids the candidate shares with the
reference, and its paired n is printed per row. A candidate whose pair_id set differs
from the reference's (e.g. a probe still writing its csv) prints a WARNING with the
counts; --strict-pairs makes that a non-zero exit. An axis with too few shared pairs
(< 5 for a floor, < 10 for rho) is NaN, printed as n/a, and keeps the candidate out of
the not-worse list.

Read-only. Its output belongs in the changelog when a checkpoint is chosen.
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import re
import sys

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

BASELINE = {"rho_flow": 0.9914, "rho_flow_20px": 0.9802}
FLOORS = (("intrinsic_albedo", "albedo"), ("intrinsic_relight", "relight"))
B = 3000
COL = "disp_med_top25"  # coverage-matched; disp_med_conf floors are confounded by abstention


def paired_delta(ref: pd.DataFrame, oth: pd.DataFrame, mask, fn, rng, col: str = COL):
    """Bootstrap the per-pair difference fn(other) - fn(ref). Negative = better."""
    a = ref[mask][col].dropna()
    idx_common = a.index.intersection(oth.index)
    a = a.loc[idx_common]
    b = oth.loc[idx_common][col]
    av, bv = a.to_numpy(), b.to_numpy()
    if len(av) < 5:
        return np.nan, np.nan, np.nan, len(av)
    idx = np.arange(len(av))
    draws = np.array(
        [fn(bv[s]) - fn(av[s]) for s in (rng.choice(idx, len(idx), replace=True) for _ in range(B))]
    )
    lo, hi = np.percentile(draws, [2.5, 97.5])
    return float(fn(bv) - fn(av)), float(lo), float(hi), len(av)


def rho_flow(sc: pd.DataFrame, band: float | None = None) -> tuple[np.ndarray, np.ndarray]:
    neg = sc[(sc.polarity == "negative") & sc.warp_magnitude.notna()]
    neg = neg[(neg.flow_target > 0) & ~(neg.hole_frac_base > 0.05)]
    if band is not None:
        neg = neg[neg.warp_magnitude <= band]
    return neg


def rho_n(ref: pd.DataFrame, oth: pd.DataFrame, band=None) -> int:
    """Number of reference negatives paired_rho bootstraps on (shared with `oth`)."""
    return len(rho_flow(ref, band).index.intersection(oth.index))


def paired_rho(ref: pd.DataFrame, oth: pd.DataFrame, rng, band=None, col: str = COL):
    """Bootstrap rho(other) - rho(ref) on shared negatives: (d, lo, hi). Positive = better.

    Three values (other scripts unpack it so); the paired n is rho_n(ref, oth, band).
    """
    neg = rho_flow(ref, band)
    idx = neg.index.intersection(oth.index)
    wm = neg.loc[idx].warp_magnitude.to_numpy()
    a, b = neg.loc[idx][col].to_numpy(), oth.loc[idx][col].to_numpy()
    if len(wm) < 10:
        return np.nan, np.nan, np.nan
    pos = np.arange(len(wm))
    draws = []
    for _ in range(B):
        s = rng.choice(pos, len(pos), replace=True)
        if len(np.unique(wm[s])) < 3:
            continue
        draws.append(spearmanr(b[s], wm[s]).statistic - spearmanr(a[s], wm[s]).statistic)
    d = np.array(draws)
    if not len(d):
        return np.nan, np.nan, np.nan
    return (
        float(spearmanr(b, wm).statistic - spearmanr(a, wm).statistic),
        *np.percentile(d, [2.5, 97.5]),
    )


def probe_res(tag: str, runs_root: str, subdir: str) -> int | None:
    """Operating resolution of a probed tag, from its .meta.json sidecar (setting.H_lr);
    None when the sidecar is absent (v1 probes, old tags)."""
    p = os.path.join(runs_root, subdir, f"probe_scores_{tag}.meta.json")
    if not os.path.isfile(p):
        return None
    with open(p, encoding="utf-8") as fh:
        return json.load(fh).get("setting", {}).get("H_lr")


def check_same_res(ref_tag: str, tags: list[str], runs_root: str, subdir: str) -> list[str]:
    """Refuse a candidate probed at a different resolution than the reference; returns a
    WARNING line for every tag whose resolution cannot be read."""
    ref = probe_res(ref_tag, runs_root, subdir)
    warnings, bad = [], []
    for t in tags:
        res = probe_res(t, runs_root, subdir)
        if (ref is None or res is None) and os.path.basename(os.path.normpath(subdir)).startswith(
            "geowarp_v2"
        ):
            raise SystemExit(
                f"geowarp_v2 score file without a .meta.json sidecar ({ref_tag if ref is None else t}); "
                "copy the sidecars together with the score CSVs"
            )
        if ref is None or res is None:
            warnings.append(
                f"note: resolution of {t} or {ref_tag} unknown (no sidecar), not checked"
            )
        elif res != ref:
            bad.append(f"{t} at {res}")
    if bad:
        raise SystemExit(
            f"resolution mismatch: reference {ref_tag} was probed at {ref}, {', '.join(bad)}; "
            "re-probe at one resolution before comparing"
        )
    return warnings


def load(tag: str, runs_root: str, subdir: str = "geowarp") -> pd.DataFrame:
    p = os.path.join(runs_root, subdir, f"probe_scores_{tag}.csv")
    df = pd.read_csv(p)
    dup = df.pair_id[df.pair_id.duplicated()].unique()
    if len(dup):
        raise SystemExit(
            f"{p}: {len(dup)} duplicated pair_id(s) (first: {dup[0]}); refusing to pair on a "
            "CSV that scored a pair twice"
        )
    return df.set_index("pair_id")


def fp_rate(sc: pd.DataFrame, col: str = COL) -> float:
    ml = sc[sc.run == "multilum_test"]
    ctrl, edits = ml[ml.pair_kind == "real_real"], ml[ml.pair_kind == "model_edit"]
    if not len(ctrl) or not len(edits):
        return np.nan
    return float((ctrl[col] >= edits[col].median()).mean())


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--run", default="geowarp_r2")
    ap.add_argument("--runs-root", default="runs")
    ap.add_argument("--ref", type=int, default=None, help="reference step (default: last)")
    ap.add_argument(
        "--ref-tag",
        default=None,
        help="reference probe tag read from --scores-subdir (e.g. v2base560 or "
        "geowarp_r3_s002000); overrides --ref, and every step of --run becomes a candidate",
    )
    ap.add_argument("--extra", nargs="*", default=[], help="extra probe tags to compare in")
    ap.add_argument("--statistic", default=COL, help="score column to compare on")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument(
        "--scores-subdir",
        default="geowarp",
        help="directory under --runs-root holding probe_scores_*.csv; geowarp_v2 for "
        "RoMa v2 runs (scripts/geowarp_probe_v2.py). All tags, --extra and --ref-tag "
        "included, are read from this one directory",
    )
    ap.add_argument(
        "--strict-pairs",
        action="store_true",
        help="exit non-zero when a candidate's pair_id set differs from the reference's "
        "(default: print a WARNING and pair on the shared pair_ids)",
    )
    return ap.parse_args(argv)


def pair_mismatch(tag: str, ref_tag: str, n_cand: int, n_ref: int, n_shared: int) -> str:
    return (
        f"WARNING: {tag} pair_ids differ from the reference {ref_tag}: {n_cand} in candidate, "
        f"{n_ref} in reference, {n_shared} shared; every axis pairs on the shared ones"
    )


def compare(args: argparse.Namespace) -> tuple[str, int, pd.DataFrame]:
    """Paired deltas of every candidate against the reference: (ref_tag, n_ref, table)."""
    rng = np.random.default_rng(args.seed)
    pat = os.path.join(args.runs_root, args.scores_subdir, f"probe_scores_{args.run}_s*.csv")
    steps = {}
    for p in sorted(glob.glob(pat)):
        m = re.search(rf"probe_scores_{re.escape(args.run)}_s(\d+)\.csv$", p.replace("\\", "/"))
        if m:
            steps[int(m.group(1))] = f"{args.run}_s{m.group(1)}"
    if not steps:
        raise SystemExit(f"no probe score files matching {pat}")
    if args.ref_tag:
        ref_step, ref_tag = None, args.ref_tag
        p = os.path.join(args.runs_root, args.scores_subdir, f"probe_scores_{ref_tag}.csv")
        if not os.path.exists(p):
            raise SystemExit(f"--ref-tag: no probe score file {p}")
    else:
        ref_step = args.ref if args.ref in steps else max(steps)
        ref_tag = steps[ref_step]
    ref = load(ref_tag, args.runs_root, args.scores_subdir)

    # A step of --run whose checkpoint file is gone (deleted after probing, or a probe row
    # from a run that never wrote it) is not a selectable checkpoint: drop it with a notice.
    # Only checked when the run directory exists, so a scores-only runs root still works.
    run_dir = os.path.join(args.runs_root, "geowarp", args.run)
    missing = []
    run_tags = []
    for s, t in sorted(steps.items()):
        if s == ref_step:
            continue
        step_s = t.rsplit("_s", 1)[1]
        if os.path.isdir(run_dir) and not os.path.isfile(
            os.path.join(run_dir, f"ckpt_step{step_s}.pt")
        ):
            missing.append(t)
        else:
            run_tags.append(t)
    tags = run_tags + list(args.extra)
    dropped = [t for t in tags if t == ref_tag]
    tags = [t for t in tags if t != ref_tag]  # before any rng draw: self-pairing is all zeros
    if not tags:
        raise SystemExit(f"no candidates left once the reference {ref_tag} is dropped")
    candidates = [(t, load(t, args.runs_root, args.scores_subdir)) for t in tags]

    res_warnings = check_same_res(ref_tag, tags, args.runs_root, args.scores_subdir)
    ref_ids = set(ref.index)
    mismatches = []
    for tag, oth in candidates:
        if set(oth.index) != ref_ids:
            n_shared = len(ref_ids & set(oth.index))
            mismatches.append(pair_mismatch(tag, ref_tag, len(oth), len(ref), n_shared))
    if mismatches and args.strict_pairs:
        raise SystemExit("\n".join(mismatches) + "\n--strict-pairs: refusing to compare")

    rows = []
    for tag, oth in candidates:
        r = {"candidate": tag, "fp_rate": fp_rate(oth, args.statistic)}
        for recipe, name in FLOORS:
            d, lo, hi, n = paired_delta(
                ref, oth, ref.recipe == recipe, np.median, rng, args.statistic
            )
            r[f"{name}_d"], r[f"{name}_lo"], r[f"{name}_hi"], r[f"n_{name}"] = d, lo, hi, n
        for name, band in (("rho", None), ("rho_le20_hf", 20)):
            d, lo, hi = paired_rho(ref, oth, rng, band=band, col=args.statistic)
            r[f"{name}_d"], r[f"{name}_lo"], r[f"{name}_hi"] = d, lo, hi
            r[f"n_{name}"] = rho_n(ref, oth, band)
        rows.append(r)
    df = pd.DataFrame(rows).set_index("candidate")
    df.attrs["dropped"] = dropped
    df.attrs["missing_ckpt"] = missing
    df.attrs["mismatches"] = mismatches
    df.attrs["res_warnings"] = res_warnings
    return ref_tag, len(ref), df


AXES = ("albedo", "relight", "rho", "rho_le20_hf")


def verdict(row, name, better_is_negative=True):
    d, lo, hi = row[f"{name}_d"], row[f"{name}_lo"], row[f"{name}_hi"]
    if np.isnan(d) or np.isnan(lo) or np.isnan(hi):
        return "n/a"
    if lo <= 0 <= hi:
        return "tied"
    good = (row[f"{name}_d"] < 0) if better_is_negative else (row[f"{name}_d"] > 0)
    return "BETTER" if good else "worse"


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    ref_tag, n_ref, df = compare(args)
    print(f"reference: {ref_tag} ({n_ref} scored pairs)")
    for t in df.attrs.get("dropped", []):
        print(f"note: {t} dropped from the candidates, it is the reference")
    for t in df.attrs.get("missing_ckpt", []):
        print(f"note: {t} dropped from the candidates, its checkpoint file is absent")
    for w in df.attrs.get("mismatches", []):
        print(w)
    for w in df.attrs.get("res_warnings", []):
        print(w)
    print()

    print(f"=== paired deltas vs {ref_tag} on {args.statistic} (negative = better) ===")
    out = []
    for tag, row in df.iterrows():
        out.append(
            {
                "candidate": tag,
                "albedo_d": row.albedo_d,
                "albedo": verdict(row, "albedo"),
                "relight_d": row.relight_d,
                "relight": verdict(row, "relight"),
                "rho_d": row.rho_d,
                "rho": verdict(row, "rho", better_is_negative=False),
                "rho_le20_hf_d": row.rho_le20_hf_d,
                "rho_le20_hf": verdict(row, "rho_le20_hf", better_is_negative=False),
                "fp": row.fp_rate,
                **{f"n_{a}": int(row[f"n_{a}"]) for a in AXES},
            }
        )
    pd.set_option("display.width", 220)
    print(pd.DataFrame(out).set_index("candidate").round(6).to_string())
    print(
        "\n95% bootstrap CIs [lo, hi] (rho_le20_hf = <= 20 px after the hole filter, "
        "0.5 px rung included; shown, not gated):"
    )

    def ci(r, name):
        lo, hi = r[f"{name}_lo"], r[f"{name}_hi"]
        return "n/a" if np.isnan(lo) or np.isnan(hi) else f"[{lo:+.6f}, {hi:+.6f}]"

    cis = pd.DataFrame(
        {name: [ci(r, name) for _, r in df.iterrows()] for name in AXES},
        index=df.index,
    )
    print(cis.to_string())

    ok = [
        t
        for t, row in df.iterrows()
        if all(verdict(row, a) != "n/a" for a in AXES)
        and verdict(row, "albedo") != "worse"
        and verdict(row, "relight") != "worse"
        and verdict(row, "rho", False) != "worse"
        and (np.isnan(row.fp_rate) or row.fp_rate <= 0.0)
    ]
    print(f"\ncandidates not significantly worse than {ref_tag} on any axis: {ok or 'none'}")
    wins = [
        t
        for t in ok
        if verdict(df.loc[t], "albedo") == "BETTER" or verdict(df.loc[t], "relight") == "BETTER"
    ]
    print(f"candidates significantly BETTER on at least one floor: {wins or 'none'}")
    print(
        "\nNote: validation loss is not a selector here. Run 2's val loss falls to step "
        "20000 while its relight floor degrades after step 8000."
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
