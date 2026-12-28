"""CLI entry point for the generation pipeline.

Exposed as the installed ``gconbench-generate`` console script and invoked
from ``scripts/generate_variations.py`` for editable-install symmetry.

Exit codes:
    0. success (or successful dry-run)
    1. config invalid
    2. provider initialisation / loader / preset setup failure
    3. partial: some cells failed (manifest still valid + failures.jsonl)
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from loguru import logger
from pydantic import ValidationError

from gconbench.generation.config import load_run_config
from gconbench.generation.runner import regenerate_flagged, run_generation


def _parse_filter_args(values: list[str] | None) -> dict[str, set[str]]:
    """Accumulate repeated keys: ``--filter name=a --filter name=b`` selects
    both presets (the documented curated-subset workflow)."""
    if not values:
        return {}
    out: dict[str, set[str]] = {}
    for raw in values:
        if "=" not in raw:
            raise SystemExit(f"--filter expects key=value, got {raw!r}")
        key, val = raw.split("=", 1)
        out.setdefault(key, set()).add(val)
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True, help="Path to run YAML.")
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print matrix size and per-provider call count, then exit 0.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Cap number of inputs (overrides config).",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Skip cells already in manifest with matching output sha256.",
    )
    parser.add_argument(
        "--filter",
        action="append",
        default=None,
        metavar="KEY=VAL",
        help="Repeatable. KEY one of: category, name, intensity.",
    )
    parser.add_argument("--workers", type=int, default=None, help="Override concurrency.workers.")
    parser.add_argument(
        "--regenerate-flagged",
        type=Path,
        default=None,
        metavar="FLAGS_JSON",
        help="Re-run only the cells flagged in the viewer (runs/<run>/regen_flags.json), "
        "overwriting their outputs, then collapse the manifest. Uses the same --config.",
    )
    parser.add_argument(
        "--keep-seed",
        action="store_true",
        help="With --regenerate-flagged: reproduce the original seed instead of drawing a "
        "fresh sample (only affects seedable local editors).",
    )
    parser.add_argument(
        "--no-write",
        action="store_true",
        help="Run providers but skip writing files / manifest (debug).",
    )
    parser.add_argument("--log-level", default="INFO", help="loguru level (default: INFO)")
    args = parser.parse_args(argv)

    logger.remove()
    logger.add(sys.stderr, level=args.log_level.upper())

    if not args.config.exists():
        logger.error(f"config not found: {args.config}")
        return 1

    try:
        cfg = load_run_config(args.config)
    except (ValidationError, ValueError) as e:
        logger.error(f"invalid config {args.config}: {e}")
        return 1

    extra_filter = _parse_filter_args(args.filter)

    try:
        if args.regenerate_flagged is not None:
            summary = regenerate_flagged(
                cfg,
                args.regenerate_flagged,
                reseed=not args.keep_seed,
                workers_override=args.workers,
            )
        else:
            summary = run_generation(
                cfg,
                dry_run=args.dry_run,
                resume=args.resume,
                no_write=args.no_write,
                extra_preset_filter=extra_filter or None,
                workers_override=args.workers,
                limit_override=args.limit,
            )
    except (KeyError, FileNotFoundError, ValueError) as e:
        logger.error(f"setup failed: {e}")
        return 2

    if args.dry_run:
        return 0

    logger.info(
        f"manifest: {summary.manifest_path}  "
        f"failures: {summary.failures_path}  "
        f"counts: ok={summary.succeeded} skipped={summary.skipped_resume} "
        f"failed={summary.failed}"
    )
    return 3 if summary.failed else 0


if __name__ == "__main__":
    sys.exit(main())
