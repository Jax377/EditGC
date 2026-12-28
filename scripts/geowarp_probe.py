"""Checkpoint-to-probe bridge: score a GeoWarp training checkpoint on the DEV
instruments with the same statistics as
scripts/roma_v1_probe.py, then place it on the benchmark axes next to the
pre-registered baseline (v1 + median-over-confident = illum-rho 0.711 /
rho-flow 0.992 / 0.983 in-band / albedo 2 px / FP 0%).

This is the probe-in-the-loop instrument: run it on each training checkpoint.
DEV set (fast, ~15-25 min on the 3090):
  - the 192 multilum real_real controls (illum-rho, FP numerator);
  - a deterministic 1-in-4 subsample of the valid multilum model edits
    (FP threshold = their median; subsampled for speed, so the FP rate here is
    a DEV variant of the pre-registered full-population number);
  - the DEV ladder half (volumes ai_001/006/011/016/021): all positives
    (appearance floors for MDGC) + <=400 negatives (rho-flow).
--full scores the complete 2,588-pair set instead (for the frozen-model runs).

Usage (main gconbench venv):
  python scripts/geowarp_probe.py --tag base                       # base roma_indoor
  python scripts/geowarp_probe.py --tag smoke200 --checkpoint runs/geowarp_smoke/ckpt_smoke.pt

Scores land in runs/geowarp/probe_scores_{tag}.csv (resumable, skip-done);
axis rows append to runs/geowarp/probe_log.csv. Guards (geowarp_probe_guards, shared
with the v2 probe): a .meta.json sidecar per tag with the weights sha256; the probe
refuses to append to a CSV with rows whose sidecar is missing or differs; --max-fail
defaults to 0 (the first per-pair exception aborts); a 0-byte or headerless CSV is new.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import sys
from pathlib import Path

import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))

import geowarp_probe_guards as guards
from roma_v1_probe import FIELDS, RUNS_ROOT, pair_stats, rows_from_manifest
from roma_v2_analyze import mdgc, within_scene_rho

DEV_VOLUMES = ("ai_001_", "ai_006_", "ai_011_", "ai_016_", "ai_021_")
OUT_DIR = RUNS_ROOT / "geowarp"
BAND_LABEL = "warp_magnitude <= 20 px, 0.5 px rung included"  # the "1-20 px" band
META_KEYS = ("probe", "backbone", "checkpoint", "model_sha256", "model_kind", "upsample_preds")
EDIT_SUBSAMPLE = 4
NEG_CAP = 400
BASELINE = {
    "illum_rho": 0.711,
    "rho_flow": 0.992,
    "rho_flow_20px": 0.983,
    "mdgc_albedo": 2.0,
    "fp_rate": 0.0,
}  # runs/roma_v2_probe/scores_v1.csv


def is_dev_ladder(scene: str) -> bool:
    return any(v in scene for v in DEV_VOLUMES)


def select_tasks(full: bool, dev_full: bool = False) -> list[dict]:
    ml = list(rows_from_manifest(RUNS_ROOT / "multilum_test" / "manifest.jsonl", "multilum_test"))
    hl = list(
        rows_from_manifest(
            RUNS_ROOT / "hypersim_ladder_v2" / "manifest.jsonl", "hypersim_ladder_v2"
        )
    )
    if full:
        # WARNING: includes the FINAL ladder half. Only for the campaign's
        # final frozen model (plan §3); use --dev-full for selected checkpoints.
        return ml + hl
    ctrl = [t for t in ml if t["pair_kind"] == "real_real"]
    bad = set(
        json.loads(Path("configs/qc/multilum_test_invalid.json").read_text(encoding="utf-8"))[
            "cells"
        ].keys()
    )
    edits = sorted(
        (t for t in ml if t["pair_kind"] == "model_edit" and t["pair_id"] not in bad),
        key=lambda t: t["pair_id"],
    )
    if not dev_full:
        edits = edits[::EDIT_SUBSAMPLE]
    dev = [t for t in hl if is_dev_ladder(t["scene"])]
    pos = [t for t in dev if t["polarity"] == "positive"]
    neg = sorted((t for t in dev if t["polarity"] == "negative"), key=lambda t: t["pair_id"])
    if not dev_full and len(neg) > NEG_CAP:
        neg = neg[:: max(1, round(len(neg) / NEG_CAP))]
    print(
        f"DEV selection: {len(ctrl)} controls, {len(edits)} edit subsample, "
        f"{len(pos)} ladder positives, {len(neg)} ladder negatives",
        flush=True,
    )
    return ctrl + edits + pos + neg


def score(model, tasks: list[dict], out_csv: Path, device: str, max_fail: int = 0) -> None:
    """Shared guards (geowarp_probe_guards): the header is flushed on a new CSV and more
    than `max_fail` per-pair exceptions abort (the old version swallowed every one)."""
    guards.score_pairs(
        lambda im_a, im_b: model.match(im_a, im_b, device=device),
        tasks,
        out_csv,
        max_fail,
        fields=FIELDS,
        stats_fn=pair_stats,
    )


def axes(sc: pd.DataFrame, stats_cols: tuple[str, ...]) -> list[dict]:
    lp = pd.read_csv(RUNS_ROOT / "multilum_test" / "eval.csv")
    lp = lp[(lp.metric == "pyiqa_lpips") & (~lp.skipped.astype(bool))][["pair_id", "value"]].rename(
        columns={"value": "lpips"}
    )
    ml = sc[sc.run == "multilum_test"].merge(lp, on="pair_id", how="left")
    ctrl = ml[ml.pair_kind == "real_real"].dropna(subset=["lpips"])
    edits = ml[ml.pair_kind == "model_edit"]

    hl = sc[sc.run == "hypersim_ladder_v2"].copy()
    for c in ("warp_magnitude", "flow_target", "hole_frac_base"):
        hl[c] = pd.to_numeric(hl[c], errors="coerce")
    neg = hl[hl.polarity == "negative"].dropna(subset=["warp_magnitude"])
    neg = neg[neg.flow_target > 0]
    neg_sky = neg[~(neg.hole_frac_base > 0.05)]
    pos = hl[hl.polarity == "positive"]

    from scipy.stats import spearmanr

    rows = []
    for col in stats_cols:
        r = {
            "statistic": col,
            "n_ctrl": len(ctrl),
            "n_edit": len(edits),
            "n_neg": len(neg),
            "n_pos": len(pos),
        }
        r["illum_rho"] = round(within_scene_rho(ctrl, col), 4)
        r["fp_rate"] = round(float((ctrl[col] >= edits[col].median()).mean()), 4)
        r["rho_flow"] = round(float(spearmanr(neg[col], neg["warp_magnitude"]).statistic), 4)
        band = neg[neg.warp_magnitude <= 20]
        r["rho_flow_20px"] = round(float(spearmanr(band[col], band["warp_magnitude"]).statistic), 4)
        for recipe, name in (
            ("intrinsic_relight", "mdgc_relight"),
            ("intrinsic_albedo", "mdgc_albedo"),
        ):
            fv = pos[pos.recipe == recipe][col].dropna().to_numpy()
            px, floor = mdgc(neg_sky, fv, col) if len(fv) else (float("nan"), float("nan"))
            r[name] = px
            r[name + "_floor_p95"] = round(floor, 5)
        rows.append(r)
    return rows


def report_manifest(sc: pd.DataFrame, tag: str) -> int:
    """Axes for a standalone manifest: rho-flow over its negatives, plus the floor
    on its identity anchors. Kept separate from `axes` because that one is defined
    against the built-in instrument set (multilum controls + the Hypersim ladder)."""
    from scipy.stats import spearmanr

    sc = sc.copy()
    for c in ("warp_magnitude", "hole_frac_base"):
        sc[c] = pd.to_numeric(sc[c], errors="coerce")
    print(f"\n=== {tag}: standalone manifest axes ===")
    for col in ("disp_med_conf", "disp_med_top25"):
        if col not in sc.columns:
            continue
        neg = sc[(sc.polarity == "negative") & (sc.warp_magnitude > 0)].dropna(subset=[col])
        anchors = sc[(sc.polarity == "negative") & (sc.warp_magnitude == 0)][col].dropna()
        if len(neg) < 10:
            continue
        band = neg[neg.warp_magnitude <= 20]
        rho = spearmanr(neg[col], neg["warp_magnitude"]).statistic
        rho_b = (
            spearmanr(band[col], band["warp_magnitude"]).statistic
            if len(band) > 5
            else float("nan")
        )
        print(
            f"  {col:16s} n_neg={len(neg):4d}  rho_flow={rho:.4f}  "
            f"rho_flow_20px[{BAND_LABEL}]={rho_b:.4f} (n={len(band)})  "
            f"identity floor median={anchors.median():.5f} p95={anchors.quantile(0.95):.5f} "
            f"(n={len(anchors)})"
        )
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True, help="short name for this checkpoint (log key)")
    ap.add_argument(
        "--checkpoint", default=None, help="training ckpt (.pt); default = base roma_indoor"
    )
    ap.add_argument(
        "--full",
        action="store_true",
        help="score the full 2,588-pair set INCLUDING the FINAL ladder half; "
        "reserved for the campaign's final frozen model",
    )
    ap.add_argument(
        "--manifest",
        default=None,
        help="score an ARBITRARY manifest instead of the built-in DEV instruments "
        "(e.g. runs/scannetpp_dev/manifest.jsonl). Reports rho-flow over its own "
        "negatives and the identity-anchor floor; does not touch probe_log.csv, "
        "whose axis columns are defined by the built-in instrument set.",
    )
    ap.add_argument(
        "--dev-full",
        action="store_true",
        help="DEV instruments without subsampling: all controls, all valid "
        "edits, the complete DEV ladder half; FINAL half untouched",
    )
    ap.add_argument("--max-fail", type=int, default=0, help="failures tolerated (default 0)")
    ap.add_argument("--limit", type=int, default=None, help="score only the first N tasks")
    ap.add_argument("--device", default="cuda", help="torch device (default cuda)")
    args = ap.parse_args()

    from romatch import roma_indoor

    device = args.device
    model = roma_indoor(device=device)
    model.upsample_preds = False  # coarse 560 warp, matches the shipped metric wrapper
    steps, model_sha, model_kind = None, None, "raw"
    if args.checkpoint:
        ck = torch.load(args.checkpoint, map_location=device, weights_only=True)
        sd = ck["model"] if isinstance(ck, dict) and "model" in ck else ck
        # Hash the WEIGHTS, not the file (survives --slim-old-ckpts), as the v2 probe does.
        model_sha = guards.weights_sha256(sd)
        model.load_state_dict(sd, strict=True)
        steps = ck.get("steps") if isinstance(ck, dict) else None
        model_kind = ck.get("model_kind", "raw") if isinstance(ck, dict) else "raw"
        print(f"loaded {args.checkpoint} (steps={steps}); all keys strict-matched", flush=True)
    model.eval()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_csv = OUT_DIR / f"probe_scores_{args.tag}.csv"
    meta = {
        "probe": "v1",
        "backbone": "roma_indoor",
        "checkpoint": str(args.checkpoint) if args.checkpoint else None,
        "model_sha256": model_sha,
        "model_kind": model_kind,
        "upsample_preds": model.upsample_preds,
        "torch": str(torch.__version__),
    }
    guards.check_meta(out_csv, meta, META_KEYS)
    if args.manifest:
        mpath = Path(args.manifest)
        tasks = list(rows_from_manifest(mpath, mpath.parent.name))[: args.limit]
        print(f"manifest selection: {len(tasks)} pairs from {mpath}", flush=True)
        score(model, tasks, out_csv, device, args.max_fail)
        return report_manifest(pd.read_csv(out_csv), args.tag)
    tasks = select_tasks(args.full, dev_full=args.dev_full)[: args.limit]
    score(model, tasks, out_csv, device, args.max_fail)
    if args.limit is not None:
        print("--limit: partial set, no axis rows written", flush=True)
        return 0

    sc = pd.read_csv(out_csv)
    rows = axes(sc, ("disp_med_conf", "disp_wmean_ab"))
    now = dt.datetime.now().isoformat(timespec="seconds")
    for r in rows:
        r.update(
            {
                "tag": args.tag,
                "checkpoint": args.checkpoint or "base_roma_indoor",
                "steps": steps,
                "scored_at": now,
                "dev_subset": not (args.full or args.dev_full),
            }
        )
    log = OUT_DIR / "probe_log.csv"
    df = pd.DataFrame(rows)
    df.to_csv(log, mode="a", header=not log.is_file(), index=False)

    pd.set_option("display.width", 220)
    print(
        f"\n=== {args.tag} on the benchmark axes (baseline: "
        f"illum-rho {BASELINE['illum_rho']}, rho-flow {BASELINE['rho_flow']}"
        f"/{BASELINE['rho_flow_20px']} in-band, albedo {BASELINE['mdgc_albedo']}px, "
        f"FP {BASELINE['fp_rate']}) ==="
    )
    print(
        df.set_index("statistic")[
            ["illum_rho", "fp_rate", "rho_flow", "rho_flow_20px", "mdgc_relight", "mdgc_albedo"]
        ].to_string()
    )
    print(f"rho_flow_20px band: {BAND_LABEL}")
    print(f"\nappended to {log}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
