"""CLI for running metrics over a CanonicalPair manifest.

    gconbench-eval --manifest runs/<run>/manifest.jsonl
    gconbench-eval --manifest m.jsonl --metrics pyiqa_ssim,depth_anything_v2_consistency
    gconbench-eval --manifest m.jsonl --device cuda --limit 20 --out results.csv
    gconbench-eval --list

Per-pair metrics run through :func:`gconbench.eval.runner.evaluate`. The
set-level ``clean_fid`` (a distribution metric) is computed once over the whole
(optionally limited) manifest. Results print as a per-metric summary and,
with ``--out``, write a tidy per-pair CSV.
"""

from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

from gconbench import metrics as metrics_pkg
from gconbench.data.manifest import read_manifest
from gconbench.eval.runner import evaluate
from gconbench.metrics import registry
from gconbench.utils.device import resolve_device
from gconbench.utils.seed import set_all_seeds

# Metrics that score a distribution, not a single pair (handled separately).
_SET_LEVEL = {"clean_fid"}

# The default panel contains the appearance and geometry baselines.
# Select the two EditGC components explicitly with
# --metrics geowarp_consistency,geometry_scorer.
_DEFAULT_METRICS = [
    # Appearance
    "pyiqa_lpips",
    "dreamsim",
    "clip_image_similarity",
    "pyiqa_ssim",
    # Geometry
    "roma_warp_consistency",
    "metric3d_normal_consistency",
    "dino_structure_distance",
    "depth_anything_v2_consistency",
    "met3r_consistency",
    "geocalib_camera_drift",
    "perspective_field_apfd",
    "pidinet_edge_consistency",
    "neurvps_vp_consistency",
    # Distribution over the full set
    "clean_fid",
]

# Nine off-panel implementations were excluded from the comparison.
# marigold, metric3d_depth, deeplsd_line, lpips_alex and pyiqa_dists use
# approaches represented above. line_vp measures convergence in one image.
# spatial_relation, object_layout and segmentation_layout did not establish
# sensitivity to geometric changes. See the appendix on excluded metrics.


def _select_metrics(arg: str | None) -> list[str]:
    if arg is None or arg == "default":
        chosen = list(_DEFAULT_METRICS)
    elif arg == "all":
        chosen = registry.all_names()
    else:
        chosen = [m.strip() for m in arg.split(",") if m.strip()]
    known = set(registry.all_names())
    unknown = [m for m in chosen if m not in known]
    if unknown:
        raise SystemExit(f"Unknown metric(s): {unknown}. Try --list. Known: {sorted(known)}")
    return chosen


def _summarise(rows: list[dict]) -> None:
    """Print per-metric n / skipped / mean over finite values."""
    by_metric: dict[str, list[dict]] = {}
    for r in rows:
        by_metric.setdefault(r["metric"], []).append(r)
    name_w = max((len(m) for m in by_metric), default=6)
    print(f"\n{'metric'.ljust(name_w)}  {'n':>4} {'skipped':>7} {'mean':>12}")
    print("-" * (name_w + 28))
    for metric in sorted(by_metric):
        cells = by_metric[metric]
        vals = [
            c["value"]
            for c in cells
            if not c["skipped"] and c.get("value") is not None and math.isfinite(c["value"])
        ]
        skipped = sum(1 for c in cells if c["skipped"])
        mean = sum(vals) / len(vals) if vals else float("nan")
        print(f"{metric.ljust(name_w)}  {len(cells):>4} {skipped:>7} {mean:>12.5f}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="gconbench-eval", description="Run metrics over a manifest."
    )
    parser.add_argument("--manifest", type=Path, help="JSONL CanonicalPair manifest.")
    parser.add_argument(
        "--metrics",
        default=None,
        help="Comma-separated metric names, or 'all' / 'default'. Default: a curated panel.",
    )
    parser.add_argument("--device", default=None, help="cuda | mps | cpu (default: auto).")
    parser.add_argument("--limit", type=int, default=None, help="Evaluate only the first N pairs.")
    parser.add_argument(
        "--out", type=Path, default=None, help="Write per-pair results to this CSV."
    )
    parser.add_argument(
        "--incremental",
        action="store_true",
        help="Write each (pair,metric) row immediately with an attempts sidecar so a native "
        "CUDA crash skips one cell on restart instead of losing the run. Requires --out; "
        "re-run the same command until done. Per-pair metrics only (set-level skipped).",
    )
    parser.add_argument("--list", action="store_true", help="List registered metrics and exit.")
    args = parser.parse_args(argv)

    metrics_pkg.load_all()  # populate the registry

    if args.list:
        for name in registry.all_names():
            cls = registry.get(name)
            dev = getattr(cls, "supported_devices", None)
            dev_s = "all" if dev is None else "/".join(sorted(dev))
            print(f"{name:40s} devices={dev_s:9s} license={getattr(cls, 'backbone_license', '?')}")
        return 0

    if args.manifest is None:
        parser.error("--manifest is required (or use --list)")
    if not args.manifest.exists():
        raise SystemExit(f"Manifest not found: {args.manifest}")

    device = resolve_device(args.device)
    # Fixed seed for reproducible eval numbers. Numerics flags are NOT set here:
    # both runners score every metric under its own declared flags
    # (gconbench.utils.torch_state.IsolatedMetric), so a flag set at this level
    # would never reach a metric. deterministic_cuda=False keeps it that way.
    set_all_seeds(0, deterministic_cuda=False)
    chosen = _select_metrics(args.metrics)
    per_pair = [m for m in chosen if m not in _SET_LEVEL]
    set_level = [m for m in chosen if m in _SET_LEVEL]
    print(f"Device: {device} | manifest: {args.manifest} | metrics: {chosen}")

    if args.incremental:
        if args.out is None:
            parser.error("--incremental requires --out")
        if set_level:
            print(
                f"note: set-level metric(s) {set_level} are skipped in --incremental mode "
                f"(they need the whole set; run a normal pass for them)",
                file=sys.stderr,
            )
        from gconbench.eval.incremental import run_incremental

        stats = run_incremental(args.manifest, per_pair, args.out, device=device)
        print(
            f"incremental: wrote {stats['written']} cell(s) of {stats['remaining_before']} "
            f"remaining -> {args.out}"
        )
        return 0

    rows: list[dict] = []
    if per_pair:
        instances = [registry.get(name)(device=device) for name in per_pair]
        rows = evaluate(args.manifest, instances, device=device, limit=args.limit)

    # Set-level metrics: one value over the (optionally limited) pair set.
    # Guarded like the per-pair runner: a single missing image here would
    # otherwise abort AFTER hours of per-pair work, before the summary and
    # before any CSV is written.
    for name in set_level:
        pairs = list(read_manifest(args.manifest))
        if args.limit is not None:
            pairs = pairs[: args.limit]
        try:
            res = registry.get(name)(device=device).compute_over_pairs(pairs)
            row = {
                "pair_id": f"<set:{len(pairs)}>",
                "metric": res.name,
                "value": res.value,
                "skipped": res.skipped,
                "reason": res.skip_reason,
                "certainty_coverage": float("nan"),
                "certainty_coverage_ba": float("nan"),
            }
        except Exception as exc:
            print(f"{name} failed: {type(exc).__name__}: {exc}", file=sys.stderr)
            row = {
                "pair_id": f"<set:{len(pairs)}>",
                "metric": name,
                "value": float("nan"),
                "skipped": True,
                "reason": f"error: {type(exc).__name__}: {str(exc)[:200]}",
                "certainty_coverage": float("nan"),
                "certainty_coverage_ba": float("nan"),
            }
        rows.append(row)

    _summarise(rows)

    if args.out is not None:
        import os

        import pandas as pd

        args.out.parent.mkdir(parents=True, exist_ok=True)
        # tmp + replace: a crash mid-write must not leave a truncated CSV at
        # the target path looking like valid-but-short results.
        tmp = args.out.with_suffix(args.out.suffix + ".tmp")
        pd.DataFrame(rows).to_csv(tmp, index=False)
        os.replace(tmp, args.out)
        print(f"\nWrote {len(rows)} rows to {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
