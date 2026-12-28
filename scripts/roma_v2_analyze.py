"""Place RoMa v2 (runs/roma_v2_probe/scores.csv) on the benchmark axes, next to v1.

Measures:
- illum-rho: within-scene |Spearman| vs pyiqa_lpips over the 192 multilum controls.
- FP rate:  fraction of controls scoring >= the median hand-validated real edit.
- rho-flow: Spearman vs measured warp_magnitude over the ladder negatives
            (all / hole_frac_base<=0.05 / <=20 px band).
- MDGC:     smallest flow bin whose median clears the p95 of the same-domain
            appearance floor (relight and albedo separately, low-sky anchors only,
            contiguous-run rule).

Runs in the MAIN gconbench venv:  python scripts/roma_v2_analyze.py
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

RUNS = Path(os.environ.get("GCONBENCH_RUNS_ROOT") or Path(__file__).resolve().parents[1] / "runs")
STATS = ["disp_wmean_ab", "disp_med_conf", "disp_wmean_sym", "disp_mean_ab"]
V1 = "roma_warp_consistency (v1, shipped)"


def within_scene_rho(df: pd.DataFrame, col: str, ref: str = "lpips") -> float:
    vals = []
    for _, g in df.groupby("scene"):
        if g[col].nunique() > 2 and g[ref].nunique() > 2:
            vals.append(abs(spearmanr(g[col], g[ref]).statistic))
    return float(np.mean(vals))


def mdgc(neg: pd.DataFrame, floor_vals: np.ndarray, col: str):
    floor = float(np.percentile(floor_vals, 95))
    g = (
        neg.groupby("flow_target")
        .agg(flow=("warp_magnitude", "median"), resp=(col, "median"), n=(col, "size"))
        .sort_values("flow")
    )
    above = (g["resp"] > floor).to_numpy()
    flows = g["flow"].to_numpy(dtype=float)
    if not above[-1]:
        return float("inf"), floor
    i = len(above) - 1
    while i > 0 and above[i - 1]:
        i -= 1
    return float(flows[i]), floor


def main() -> int:
    sc = pd.read_csv(RUNS / "roma_v2_probe" / "scores.csv")
    print(f"probe rows: {len(sc)}  (per run: {sc['run'].value_counts().to_dict()})")

    # ---- multilum side: controls + edits, with LPIPS and v1 joined ----
    ev = pd.read_csv(RUNS / "multilum_test" / "eval.csv")
    lp = ev[(ev.metric == "pyiqa_lpips") & (~ev.skipped.astype(bool))][["pair_id", "value"]].rename(
        columns={"value": "lpips"}
    )
    v1 = pd.read_csv(RUNS / "multilum_test" / "eval_roma.csv")
    v1 = v1[(v1.metric == "roma_warp_consistency") & (~v1.skipped.astype(bool))][
        ["pair_id", "value"]
    ].rename(columns={"value": "v1"})
    ml = (
        sc[sc.run == "multilum_test"]
        .merge(lp, on="pair_id", how="left")
        .merge(v1, on="pair_id", how="left")
    )
    ctrl = ml[ml.pair_kind == "real_real"].dropna(subset=["lpips"])
    inval = json.loads((Path("configs/qc/multilum_test_invalid.json")).read_text(encoding="utf-8"))
    bad = set(inval["cells"].keys())
    edits = ml[(ml.pair_kind == "model_edit") & (~ml.pair_id.isin(bad))]
    print(f"controls with LPIPS: {len(ctrl)}   valid edits: {len(edits)}   excluded: {len(bad)}")

    # ---- ladder side ----
    hl = sc[sc.run == "hypersim_ladder_v2"].copy()
    for c in ("warp_magnitude", "flow_target", "hole_frac_base"):
        hl[c] = pd.to_numeric(hl[c], errors="coerce")
    neg = hl[hl.polarity == "negative"].dropna(subset=["warp_magnitude"])
    neg = neg[neg.flow_target > 0]
    neg_sky = neg[~(neg.hole_frac_base > 0.05)]
    pos = hl[hl.polarity == "positive"]

    rows = []
    for col in STATS:
        r = {"statistic": col}
        r["illum_rho"] = within_scene_rho(ctrl, col)
        med_edit = edits[col].median()
        r["fp_rate"] = float((ctrl[col] >= med_edit).mean())
        r["rho_flow"] = float(spearmanr(neg[col], neg["warp_magnitude"]).statistic)
        r["rho_flow_lowsky"] = float(spearmanr(neg_sky[col], neg_sky["warp_magnitude"]).statistic)
        band = neg[neg.warp_magnitude <= 20]
        r["rho_flow_20px"] = float(spearmanr(band[col], band["warp_magnitude"]).statistic)
        for recipe, name in (
            ("intrinsic_relight", "mdgc_relight"),
            ("intrinsic_albedo", "mdgc_albedo"),
        ):
            fv = pos[pos.recipe == recipe][col].dropna().to_numpy()
            px, floor = mdgc(neg_sky, fv, col)
            r[name] = px
            r[name + "_floor_p95"] = round(floor, 5)
        rows.append(r)

    # v1 reference row (multilum axes recomputed pair-exact; ladder axes from panel)
    ref = {
        "statistic": V1,
        "illum_rho": within_scene_rho(ctrl.dropna(subset=["v1"]), "v1"),
        "fp_rate": float((ctrl["v1"] >= edits["v1"].median()).mean()),
        "rho_flow": 0.989,
        "rho_flow_lowsky": 0.991,
        "rho_flow_20px": 0.977,
        "mdgc_relight": 0.5,
        "mdgc_albedo": 5.0,
    }
    rows.append(ref)

    out = pd.DataFrame(rows).set_index("statistic")
    pd.set_option("display.width", 200)
    print("\n=== RoMa v2 on the benchmark axes (v1 reference in last row) ===")
    print(out.round(3).to_string())
    out.to_csv(RUNS / "roma_v2_probe" / "axes.csv")

    # crossing table for the primary statistic, albedo floor
    fv = pos[pos.recipe == "intrinsic_albedo"]["disp_wmean_ab"].dropna().to_numpy()
    floor = float(np.percentile(fv, 95))
    g = (
        neg_sky.groupby("flow_target")
        .agg(
            flow=("warp_magnitude", "median"),
            resp=("disp_wmean_ab", "median"),
            n=("disp_wmean_ab", "size"),
        )
        .sort_values("flow")
    )
    print(f"\n=== disp_wmean_ab vs albedo ceiling {floor:.4f} ===")
    for t, r in g.iterrows():
        print(
            f"  {t:>6.1f}px  median {r['resp']:.4f}  n={int(r['n'])}  {'YES' if r['resp'] > floor else 'no'}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
