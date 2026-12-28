"""Module-form CLI: ``python -m gconbench.viewer --run-id <id>``.

Identical to ``scripts/launch_viewer.py``, exposed as a module entry so it
works after ``uv pip install -e .`` without needing to know the repo layout.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from loguru import logger

from gconbench.data.manifest import read_manifest
from gconbench.utils.paths import data_root, runs_root
from gconbench.viewer import previews
from gconbench.viewer.manifest_builder import (
    annotate_availability,
    build,
    read_failures,
    scan_diagnostics,
)
from gconbench.viewer.scores import find_scores_csv, load_scores
from gconbench.viewer.server import run_server


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Launch the GConBench viewer for a generation run.",
    )
    parser.add_argument(
        "--run-id",
        required=True,
        help="Run identifier under GCONBENCH_RUNS_ROOT (e.g. smoke_vertex).",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=0,
        help="Port to bind (default 0 = OS picks a free port).",
    )
    parser.add_argument(
        "--no-open",
        action="store_true",
        help="Do not auto-open a browser tab on launch.",
    )
    parser.add_argument(
        "--no-previews",
        action="store_true",
        help="Skip JPEG preview generation. Viewer falls back to full-res only.",
    )
    parser.add_argument(
        "--rebuild-previews",
        action="store_true",
        help="Regenerate every preview JPEG even if cached.",
    )
    parser.add_argument(
        "--scores",
        type=str,
        default=None,
        help=(
            "Path to a gconbench-eval results CSV. Default: auto-detect "
            "runs/<run-id>/eval*.csv. Pass an empty string to show no scores."
        ),
    )
    parser.add_argument(
        "--no-failures",
        action="store_true",
        help=(
            "Ignore failures.jsonl. Use when a campaign was retried after the "
            "failures were logged: superseded rows otherwise show up as empty "
            "phantom scenes (no input, no output) alongside the real ones."
        ),
    )
    parser.add_argument(
        "--log-level",
        default="INFO",
        help="loguru level (default INFO).",
    )
    args = parser.parse_args(argv)

    logger.remove()
    logger.add(sys.stderr, level=args.log_level.upper())

    run_dir = runs_root() / args.run_id
    manifest_path = run_dir / "manifest.jsonl"
    failures_path = run_dir / "failures.jsonl"
    if not manifest_path.exists():
        logger.error(f"manifest not found: {manifest_path}")
        return 1

    logger.info(f"loading manifest: {manifest_path}")
    pairs = list(read_manifest(manifest_path))
    failures = [] if args.no_failures else read_failures(failures_path)
    logger.info(f"loaded {len(pairs)} pairs, {len(failures)} failures from {run_dir.name}")

    # --scores semantics: omitted -> auto-detect; "" -> explicitly no scores;
    # a given path that does not parse to any rows is an error (a typo'd path
    # silently showing "no scores" would hide real eval problems).
    if args.scores is None:
        scores_path = find_scores_csv(run_dir)
    elif not args.scores.strip():
        scores_path = None
    else:
        scores_path = Path(args.scores)
        if not scores_path.is_file():
            logger.error(f"--scores file not found: {scores_path}")
            return 1
    scores = load_scores(scores_path)
    if args.scores and scores.is_empty:
        logger.error(f"--scores {scores_path} contains no parseable score rows")
        return 1
    if scores.is_empty:
        logger.info("no eval scores found (run `gconbench-eval --out ...` to add them)")
    else:
        n_scored = sum(len(m) for m in scores.by_pair.values())
        logger.info(
            f"loaded {n_scored} metric scores for {len(scores.by_pair)} pairs "
            f"({len(scores.set_level)} set-level) from {scores.source}"
        )

    layers_available = scan_diagnostics(run_dir)
    if layers_available:
        n_layers = sum(len(v) for v in layers_available.values())
        logger.info(f"diagnostics cache: {n_layers} layers across {len(layers_available)} metrics")

    viewer_manifest = build(
        pairs, failures, run_id=args.run_id, scores=scores, layers_available=layers_available
    )
    # Per-cell availability (which layers + diff exist on disk for each pair),
    # so the frontend offers only what is live for the current cell instead of
    # probing for absence with 404s.
    annotate_availability(
        viewer_manifest,
        diag_cache=run_dir / "viewer_cache" / "diagnostics",
        data_root=data_root(),
    )
    logger.info(
        f"viewer manifest: {len(viewer_manifest['scenes'])} scenes, "
        f"{len(viewer_manifest['preset_meta'])} presets, "
        f"{len(viewer_manifest['provider_ids'])} providers"
    )

    preview_cache: Path = previews.cache_dir_for_run(runs_root(), args.run_id)
    if not args.no_previews:
        previews.ensure(pairs, preview_cache, rebuild=args.rebuild_previews)
    else:
        preview_cache.mkdir(parents=True, exist_ok=True)
        logger.info("preview generation skipped (--no-previews)")

    try:
        run_server(
            viewer_manifest,
            run_id=args.run_id,
            preview_cache=preview_cache,
            port=args.port,
            open_browser=not args.no_open,
        )
    except OSError as e:
        logger.error(f"could not bind port {args.port}: {e}")
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
