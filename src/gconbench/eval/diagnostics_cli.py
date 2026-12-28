"""Precompute visual metric diagnostics for the viewer.

    gconbench-diagnostics --run-id smoke_vertex
    gconbench-diagnostics --run-id r --metrics pidinet_edge_consistency,depth_anything_v2_consistency
    gconbench-diagnostics --run-id r --limit 20 --device cuda

For every pair in a run's manifest, this runs each layer-capable metric's
``render_diagnostics`` (see :mod:`gconbench.metrics.diagnostics`) and writes the
rendered artifacts under ``runs/<id>/viewer_cache/diagnostics/``:

    <metric>/<layer>/<pair_id>__input.png    heatmap / rgb layers
    <metric>/<layer>/<pair_id>__output.png
    <metric>/<layer>/<pair_id>.json          overlay layers (image-space vectors)
    index.json                               {metric: {layer: {"kind": ...}}}

This is the heavy, offline step (it loads metric backbones, possibly on GPU).
The viewer process never calls it; it only serves the cached files. Per-pair
failures are caught and logged so one bad pair or one unavailable backbone does
not abort the run (mirrors the eval runner).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import uuid
from pathlib import Path
from typing import Any

from loguru import logger

from gconbench import metrics as metrics_pkg
from gconbench.data.manifest import read_manifest
from gconbench.metrics import registry
from gconbench.metrics.diagnostics import (
    HEATMAP,
    NORM_FIXED01,
    NORM_ROBUST_INDEPENDENT,
    OVERLAY,
    RGB,
    DiagnosticLayer,
    SupportsDiagnostics,
)
from gconbench.utils.device import is_supported, resolve_device
from gconbench.utils.paths import runs_root
from gconbench.viz import colormap

# Curated default panel: the all-device, visually-legible layers. Metrics that
# do not (yet) implement render_diagnostics are filtered out with a warning, so
# this list can name metrics whose layer lands in a later phase.
_DEFAULT_DIAGNOSTIC_METRICS = [
    "depth_anything_v2_consistency",
    "depth_anything_v2_vs_gt",
    "metric3d_normal_vs_gt",
    "geocalib_gravity_vs_gt",  # owns the single horizon layer (FoV's was a duplicate)
    "pidinet_edge_consistency",
    "perspective_field_apfd",
    "pyiqa_ssim",  # appearance dissimilarity map (appearance-floor diagnostic)
]


def _select(arg: str | None) -> list[str]:
    if arg is None or arg == "default":
        return list(_DEFAULT_DIAGNOSTIC_METRICS)
    if arg == "all":
        return registry.all_names()
    chosen = [m.strip() for m in arg.split(",") if m.strip()]
    known = set(registry.all_names())
    unknown = [m for m in chosen if m not in known]
    if unknown:
        raise SystemExit(f"Unknown metric(s): {unknown}. Try `gconbench-eval --list`.")
    return chosen


def _layer_index_entry(layer: DiagnosticLayer) -> dict[str, str]:
    """Index metadata for one layer: kind, toggle label, and optional per-half labels.

    The per-half labels (``input_label`` / ``output_label``, e.g. "GT" / "pred") let
    the viewer name the two compare halves; omitted when the layer declares none so
    the frontend keeps its generic fallback.
    """
    entry = {"kind": layer.kind, "label": layer.label or layer.name}
    if layer.input_label is not None:
        entry["input_label"] = layer.input_label
    if layer.output_label is not None:
        entry["output_label"] = layer.output_label
    return entry


def _merge_index(
    existing: dict[str, dict[str, dict[str, str]]],
    new: dict[str, dict[str, dict[str, str]]],
) -> dict[str, dict[str, dict[str, str]]]:
    """Merge a run's index into the existing one (per metric/layer override).

    Lets separate invocations accumulate, e.g. all-device layers computed on a
    laptop and CUDA layers (normals, vanishing points) computed on a GPU box.
    """
    merged = {m: dict(layers) for m, layers in existing.items()}
    for metric_name, layers in new.items():
        merged.setdefault(metric_name, {}).update(layers)
    return merged


def _atomic_write(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.parent / f".tmp_{uuid.uuid4().hex}"
    tmp.write_bytes(data)
    tmp.replace(path)


def _write_index(diag_root: Path, new_entries: dict[str, dict[str, dict[str, str]]]) -> None:
    """Read-merge-write the layer index atomically.

    Called incrementally during the run (the index is tiny), so an interrupt
    at pair 900/1000 of a GPU pass keeps every layer written so far instead of
    losing the whole index. On Windows, ``replace`` can raise PermissionError
    while the viewer holds index.json open; retry briefly, then defer to the
    next incremental write rather than killing the run.
    """
    diag_root.mkdir(parents=True, exist_ok=True)
    index_path = diag_root / "index.json"
    existing: dict[str, dict[str, dict[str, str]]] = {}
    if index_path.exists():
        try:
            loaded = json.loads(index_path.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                existing = loaded
        except (json.JSONDecodeError, OSError):
            pass
    merged = _merge_index(existing, new_entries)
    data = json.dumps(merged, indent=2).encode("utf-8")
    for attempt in range(3):
        try:
            _atomic_write(index_path, data)
            return
        except PermissionError:
            time.sleep(0.2 * (attempt + 1))
    logger.warning(f"index busy, could not update {index_path}; retrying on next write")


def _render_layer(layer: DiagnosticLayer, out_dir: Path, pair_id: str) -> None:
    """Write one layer's input/output artifacts under ``out_dir``."""
    out_dir.mkdir(parents=True, exist_ok=True)
    if layer.kind == HEATMAP:
        if layer.normalize == NORM_FIXED01:
            in_png = colormap.heatmap_png(layer.input, lo=0.0, hi=1.0)
            out_png = colormap.heatmap_png(layer.output, lo=0.0, hi=1.0)
        elif layer.normalize == NORM_ROBUST_INDEPENDENT:
            # Each side stretched to its own robust range (depth / line-distance
            # fields have arbitrary, per-image and per-resolution scale).
            in_png = colormap.heatmap_png(layer.input)
            out_png = colormap.heatmap_png(layer.output)
        else:  # NORM_ROBUST: shared range, so equal values map to equal colours
            import numpy as np

            both = np.concatenate(
                [np.asarray(layer.input).ravel(), np.asarray(layer.output).ravel()]
            )
            lo, hi = colormap.robust_range(both)
            in_png = colormap.heatmap_png(layer.input, lo=lo, hi=hi)
            out_png = colormap.heatmap_png(layer.output, lo=lo, hi=hi)
        _atomic_write(out_dir / f"{pair_id}__input.png", in_png)
        _atomic_write(out_dir / f"{pair_id}__output.png", out_png)
    elif layer.kind == RGB:
        _atomic_write(out_dir / f"{pair_id}__input.png", colormap.encode_png(layer.input))
        _atomic_write(out_dir / f"{pair_id}__output.png", colormap.encode_png(layer.output))
    elif layer.kind == OVERLAY:
        # allow_nan=False: a NaN vector coordinate would serialize to a token
        # JSON.parse rejects, so the layer would silently never render in the
        # viewer. Raising here turns it into a counted per-layer failure.
        payload = json.dumps(
            {"input": layer.input, "output": layer.output}, allow_nan=False
        ).encode("utf-8")
        _atomic_write(out_dir / f"{pair_id}.json", payload)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="gconbench-diagnostics",
        description="Precompute visual metric diagnostics for the viewer.",
    )
    parser.add_argument("--run-id", required=True, help="Run id under GCONBENCH_RUNS_ROOT.")
    parser.add_argument("--manifest", type=Path, default=None, help="Override manifest path.")
    parser.add_argument(
        "--metrics",
        default=None,
        help="Comma-separated metric names, or 'all' / 'default'. Default: curated layer panel.",
    )
    parser.add_argument("--device", default=None, help="cuda | mps | cpu (default: auto).")
    parser.add_argument("--limit", type=int, default=None, help="Only the first N pairs.")
    parser.add_argument("--log-level", default="INFO")
    args = parser.parse_args(argv)

    logger.remove()
    logger.add(sys.stderr, level=args.log_level.upper())

    run_dir = runs_root() / args.run_id
    manifest_path = args.manifest or (run_dir / "manifest.jsonl")
    if not manifest_path.exists():
        logger.error(f"manifest not found: {manifest_path}")
        return 1

    device = resolve_device(args.device)
    metrics_pkg.load_all()
    chosen = _select(args.metrics)

    # Instantiate, keep only metrics that expose diagnostics on this device.
    instances: list[Any] = []
    for name in chosen:
        inst = registry.get(name)(device=device)
        if not isinstance(inst, SupportsDiagnostics):
            logger.info(f"{name}: no render_diagnostics, skipping (no visual layer)")
            continue
        if not is_supported(device, getattr(inst, "supported_devices", None)):
            logger.warning(f"{name}: device {device} unsupported, skipping")
            continue
        instances.append(inst)
    if not instances:
        logger.error("no layer-capable metrics selected; nothing to do")
        return 1

    diag_root = run_dir / "viewer_cache" / "diagnostics"
    logger.info(f"device={device} metrics={[m.name for m in instances]} -> {diag_root}")

    index: dict[str, dict[str, dict[str, str]]] = {}
    n_pairs = 0
    n_written = 0
    n_failed = 0
    for i, pair in enumerate(read_manifest(manifest_path)):
        if args.limit is not None and i >= args.limit:
            break
        n_pairs += 1
        wrote_this_pair = False
        for metric in instances:
            try:
                bundle = metric.render_diagnostics(pair)
            except Exception as exc:
                logger.warning(
                    f"{metric.name} diagnostics failed on {pair.pair_id}: "
                    f"{type(exc).__name__}: {exc}"
                )
                n_failed += 1
                continue
            for layer in bundle.layers:
                out_dir = diag_root / metric.name / layer.name
                try:
                    _render_layer(layer, out_dir, pair.pair_id)
                except Exception as exc:
                    logger.warning(
                        f"{metric.name}/{layer.name} render failed on {pair.pair_id}: {exc}"
                    )
                    n_failed += 1
                    continue
                index.setdefault(metric.name, {})[layer.name] = _layer_index_entry(layer)
                n_written += 1
                wrote_this_pair = True
        # Incremental: an interrupt mid-run keeps the index in sync with the
        # artifacts written so far (the file is tiny; rewriting it per pair is
        # negligible next to a backbone forward).
        if wrote_this_pair:
            _write_index(diag_root, index)

    # Merge into any existing index so separate invocations (e.g. all-device on
    # one machine, CUDA layers on another) accumulate rather than clobber.
    _write_index(diag_root, index)
    index_path = diag_root / "index.json"

    logger.info(
        f"done: {n_pairs} pairs, {n_written} layer-artifacts written, {n_failed} failures. "
        f"index: {index_path}"
    )
    for m, layers in index.items():
        summary = ", ".join(f"{ln}[{d['kind']}]" for ln, d in layers.items())
        logger.info(f"  {m}: {summary}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
