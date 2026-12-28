"""Ingest: run a dataset adapter and write its pairs to a run manifest.

This is the bridge that lets the dataset-GT half reach the same hub the
generation half uses. An adapter (holicity / hypersim / multilum /
aligned_images) yields GT-bearing or positive-control ``CanonicalPair`` rows;
ingest writes them to ``runs/<run-id>/manifest.jsonl`` - exactly the file
``gconbench-view``, ``gconbench-eval``, and ``gconbench-diagnostics`` already
read. No new format and no new reader: the viewer browses the GT scenes, eval
runs both the ``*_vs_gt`` metrics (on pairs that carry the GT) and the
self-consistency metrics (the runner skips a metric whose required GT is absent),
and diagnostics renders the GT / error layers.

    gconbench-ingest --source holicity --run-id holicity_gt --limit 50

The resulting manifest can also seed a chained generation run (the ``manifest``
input loader), so model edits of the ingested captures land in the same run and
group into the same scene (``provenance["scene_key"]``).
"""

from __future__ import annotations

import argparse
import ast
import itertools
import sys
from pathlib import Path
from typing import Any

from loguru import logger

from gconbench.data.adapters import all_sources, build_adapter
from gconbench.data.adapters._base import SourceAdapter
from gconbench.data.manifest import write_manifest
from gconbench.utils.paths import runs_root


def parse_adapter_opts(items: list[str] | None) -> dict[str, Any]:
    """Parse repeated ``--adapter-opt k=v`` into constructor kwargs.

    Values go through ``ast.literal_eval`` so tuples, ints, floats, ``None`` and
    bools arrive with the right type (``flow_targets=(0,2,5,10)`` stays a tuple of
    numbers, not the string ``"(0,2,5,10)"``). A value that does not parse as a
    Python literal is kept as a plain string, which is what a bare ``name=foo``
    wants. Malformed items (no ``=``) raise rather than being skipped.
    """
    opts: dict[str, Any] = {}
    for item in items or []:
        key, sep, raw = item.partition("=")
        if not sep or not key.strip():
            raise ValueError(f"--adapter-opt expects k=v, got {item!r}")
        try:
            value: Any = ast.literal_eval(raw)
        except (ValueError, SyntaxError):
            value = raw  # a bare string
        opts[key.strip()] = value
    return opts


def ingest(
    adapter: SourceAdapter,
    *,
    run_id: str,
    manifest_name: str = "manifest.jsonl",
    limit: int | None = None,
) -> tuple[Path, int]:
    """Write an adapter's pairs to ``runs/<run_id>/<manifest_name>``.

    Returns ``(manifest_path, n_rows)``. The write is atomic (tmp + replace) and
    streams the adapter lazily, so a partial dataset still yields a valid manifest
    of whatever resolved.
    """
    pairs = adapter.pairs()
    if limit is not None:
        pairs = itertools.islice(pairs, limit)
    out = runs_root() / run_id / manifest_name
    n = write_manifest(out, pairs)
    logger.info(f"ingested {n} pairs from {adapter.source_id} -> {out}")
    return out, n


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        prog="gconbench-ingest",
        description="Run a dataset adapter and write a CanonicalPair manifest.",
    )
    ap.add_argument("--source", required=True, choices=all_sources(), help="dataset adapter to run")
    ap.add_argument("--run-id", required=True, help="output run dir under GCONBENCH_RUNS_ROOT")
    ap.add_argument("--limit", type=int, default=None, help="cap the number of pairs")
    ap.add_argument("--manifest-name", default="manifest.jsonl")
    ap.add_argument(
        "--adapter-opt",
        action="append",
        metavar="K=V",
        help=(
            "adapter constructor kwarg, repeatable; values are Python literals "
            "(e.g. --adapter-opt flow_targets=(0,2,5,10,20,40,80,160) "
            "--adapter-opt max_cams_per_scene=2)"
        ),
    )
    args = ap.parse_args(argv)

    adapter = build_adapter(args.source, **parse_adapter_opts(args.adapter_opt))
    out, n = ingest(adapter, run_id=args.run_id, manifest_name=args.manifest_name, limit=args.limit)
    if n == 0:
        print(
            f"WARNING: 0 pairs ingested from {args.source}; is the dataset present "
            f"under GCONBENCH_DATA_ROOT?",
            file=sys.stderr,
        )
    print(f"ingested {n} pairs from {args.source} -> {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
