"""gconbench-calibrate: estimator-vs-GT noise floor, synthwarp separation, Audit B.

Three subcommands, the calibration half of the metric-design loop:

  floor       estimator-vs-GT noise floor on a GT dataset (HoliCity / Hypersim):
              the per-backbone error on TRUE geometry, which bounds the smallest
              geometry change a self-consistency metric built on it can resolve.

  separation  synthetic-warp separation + monotonicity report: per metric, how
              well it separates geometry-broken negatives from preserved positives
              (AUROC, d-prime, Youden) and whether it rises with the true warp
              severity (Spearman per family).

  failures    Audit B: WHERE and WHY each metric fails. Ranks the geometry-
              preserved controls by drift (the inspection queue), splits each
              metric's false-positive floor into appearance-explained (comparator
              leak) and unexplained (estimator instability), and plots appearance
              sensitivity against geometry sensitivity, one point per metric.

    gconbench-calibrate floor --source holicity --metric depth_anything_v2_vs_gt
    gconbench-calibrate separation --run-id calibration_synthwarp
    gconbench-calibrate failures --run-id multilum_test --cards

Analysis lives in gconbench.eval.gt_validate (floor), gconbench.eval.calibration
(separation) and gconbench.eval.failure_analysis (failures); this is the thin CLI.
"""

from __future__ import annotations

import argparse
import csv
import itertools
import math
import sys
from pathlib import Path

from gconbench.data.adapters import GT_SOURCES, build_adapter
from gconbench.eval.calibration import build_report
from gconbench.eval.gt_validate import summarize, validate, write_csv
from gconbench.metrics.base import Metric
from gconbench.utils.paths import runs_root
from gconbench.viewer.scores import find_scores_csv

# vs-GT metric -> its headline noise-floor diagnostic key. The metric classes are
# imported lazily (they pull torch) so `separation` stays light.
_FLOOR_KEYS = {
    "depth_anything_v2_vs_gt": "absrel",
    "geocalib_fov_vs_gt": "fov_err_deg",
    "geocalib_gravity_vs_gt": "roll_err_deg",
    "metric3d_depth_vs_gt": "absrel",
    "metric3d_normal_vs_gt": "median_deg",
}


def _build_floor_metric(name: str, device: str | None) -> Metric:
    from gconbench.metrics.calibration import GeoCalibFovVsGT, GeoCalibGravityVsGT
    from gconbench.metrics.depth import DepthAnythingV2VsGT
    from gconbench.metrics.metric3d import Metric3DDepthVsGT, Metric3DNormalVsGT

    classes = {
        "depth_anything_v2_vs_gt": DepthAnythingV2VsGT,
        "geocalib_fov_vs_gt": GeoCalibFovVsGT,
        "geocalib_gravity_vs_gt": GeoCalibGravityVsGT,
        "metric3d_depth_vs_gt": Metric3DDepthVsGT,
        "metric3d_normal_vs_gt": Metric3DNormalVsGT,
    }
    return classes[name](device=device)


def _cmd_floor(args: argparse.Namespace) -> int:
    adapter = build_adapter(args.source)
    metric = _build_floor_metric(args.metric, args.device)
    floor_key = _FLOOR_KEYS[args.metric]
    rows = validate(itertools.islice(adapter.pairs(), args.limit), metric)
    out = (
        Path(args.out)
        if args.out
        else runs_root() / f"gt_validate_{args.source}" / f"{args.metric}.csv"
    )
    write_csv(rows, out)
    floor = summarize(rows, key=floor_key)
    skipped = sum(1 for r in rows if r.get("skipped"))
    print(f"[{args.source}/{args.metric}] {len(rows)} pairs, {skipped} skipped -> {out}")
    print(f"  noise floor ({floor_key}) over {int(floor['count'])} GT images:")
    print(
        f"    median = {floor['median']:.4f}   mean = {floor['mean']:.4f}   p90 = {floor['p90']:.4f}"
    )
    d1 = summarize(rows, key="delta1")
    if d1["count"]:
        print(f"    median delta1 = {d1['median']:.4f}")
    return 0


def _cmd_separation(args: argparse.Namespace) -> int:
    run_dir = runs_root() / args.run_id
    manifest_path = Path(args.manifest) if args.manifest else run_dir / "manifest.jsonl"
    scores_csv = Path(args.scores) if args.scores else find_scores_csv(run_dir)
    if not manifest_path.is_file():
        raise SystemExit(f"manifest not found: {manifest_path}")
    if scores_csv is None or not Path(scores_csv).is_file():
        raise SystemExit(f"no eval CSV found under {run_dir}; run gconbench-eval first")

    rows = build_report(manifest_path, Path(scores_csv))
    out = Path(args.out) if args.out else run_dir / "calibration_report.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    fields: list[str] = []
    for r in rows:
        for k in r:
            if k not in fields:
                fields.append(k)
    with open(out, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)

    sep = [r for r in rows if r["kind"] == "separation"]
    print(f"calibration report -> {out}  ({len(sep)} metrics)")
    print(f"{'metric':32} {'grp':10} {'AUROC':>7} {'d-prime':>8} {'n_brk':>6} {'n_prsv':>6}")
    for r in sorted(
        sep, key=lambda r: (r["group"], -(r["auroc"] if not math.isnan(r["auroc"]) else -1))
    ):
        print(
            f"{r['metric']:32} {r['group']:10} {r['auroc']:>7} {r['dprime']:>8} "
            f"{r['n_broken']:>6} {r['n_preserved']:>6}"
        )
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        prog="gconbench-calibrate",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    sub = ap.add_subparsers(dest="cmd", required=True)

    f = sub.add_parser("floor", help="estimator-vs-GT noise floor on a GT dataset")
    f.add_argument("--source", default="holicity", choices=sorted(GT_SOURCES))
    f.add_argument("--metric", default="depth_anything_v2_vs_gt", choices=sorted(_FLOOR_KEYS))
    f.add_argument("--limit", type=int, default=50, help="max GT images to evaluate")
    f.add_argument("--device", default=None, help="cuda|mps|cpu (default: auto)")
    f.add_argument("--out", default=None, help="output CSV path (default under runs/)")
    f.set_defaults(func=_cmd_floor)

    s = sub.add_parser("separation", help="synthwarp separation + monotonicity report")
    s.add_argument("--run-id", default="calibration_synthwarp")
    s.add_argument("--manifest", default=None, help="default runs/<run-id>/manifest.jsonl")
    s.add_argument("--scores", default=None, help="default newest eval*.csv under the run dir")
    s.add_argument("--out", default=None, help="default runs/<run-id>/calibration_report.csv")
    s.set_defaults(func=_cmd_separation)

    # Audit B. Imported here rather than at module scope so `floor` and
    # `separation` do not pay for pandas/matplotlib on every invocation.
    from gconbench.eval.failure_cli import add_parser as _add_failures

    _add_failures(sub)

    args = ap.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    sys.exit(main())
