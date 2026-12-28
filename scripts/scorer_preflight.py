"""Validate EditGC matcher and head checkpoints before evaluating image pairs.

The checks run in the following order.

* default (CPU; run it with CUDA_VISIBLE_DEVICES=-1): the metric's own setup
  (gconbench.metrics.geometry_scorer.resolve_setup): the checkpoint pins and the shipped
  metric's checkpoint checks (GCONBENCH_GEOWARP_V2_CKPT / _SHA256: base, EMA, train_res,
  the weights hash), the scorer tag of the same weights, the head pins
  (GCONBENCH_SCORER_HEAD / _SHA256: the file exists and hashes to the pin) and the head's
  matcher tag against the checkpoint's;
* ``--csv <eval file>`` (repeatable, CPU): the file's sidecar ``<file>.ckpt.json`` names
  exactly this setup; a file or an ``.attempts`` record without a sidecar is refused (its
  rows cannot be attributed to a head and a checkpoint);
* ``--manifest <path>`` (GPU): additionally starts the romav2 worker and scores the
  manifest's first pair through the eval harness wrapper. Any failure or skip exits 1.

On success it prints the sidecar of this setup as one JSON line on stdout (metric,
checkpoint, weights_sha256, matcher, head, head_sha256, and ``tag`` with ``--tag``). Of the
scored pair it reports the id and whether the value is a finite number, never the value.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

from gconbench.data.manifest import read_manifest
from gconbench.metrics.geometry_scorer import GeometryScorer, resolve_setup
from gconbench.utils.torch_state import IsolatedMetric

SIDECAR_SUFFIX = ".ckpt.json"


def sidecar_of(csv_path: str | Path) -> Path:
    return Path(str(csv_path) + SIDECAR_SUFFIX)


def check_sidecar(csv_path: str | Path, want: dict) -> str | None:
    """Why ``csv_path`` cannot be scored with the setup ``want``, or None. A sidecar must
    hold every field of ``want`` with the same value; without one, neither the file nor its
    ``.attempts`` record may exist."""
    csv_path = Path(csv_path)
    side = sidecar_of(csv_path)
    if side.is_file():
        have = json.loads(side.read_text(encoding="utf-8-sig"))  # PowerShell 5.1 writes a BOM
        diff = {k: (have.get(k), v) for k, v in want.items() if have.get(k) != v}
        if diff:
            fields = ", ".join(f"{k}: file {a!r} vs this call {b!r}" for k, (a, b) in diff.items())
            return f"{side} names another setup ({fields})"
        return None
    attempts = Path(str(csv_path) + ".attempts")
    if csv_path.exists() or attempts.exists():
        return (
            f"{csv_path} (or its .attempts record) exists without {side.name}; its rows "
            "cannot be attributed to a head and a checkpoint"
        )
    return None


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--manifest", default=None, help="score this manifest's first pair (GPU)")
    ap.add_argument("--csv", action="append", default=[], help="an eval file of this call")
    ap.add_argument("--tag", default=None, help="the file tag (written into the sidecar)")
    args = ap.parse_args(argv)
    try:
        setup, _ = resolve_setup()
    except Exception as exc:
        print(f"preflight: pins refused: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1
    want = setup.record()
    if args.tag is not None:
        want["tag"] = args.tag
    for c in args.csv:
        why = check_sidecar(c, want)
        if why:
            print(f"preflight: refused: {why}", file=sys.stderr)
            return 1
    if args.manifest:
        pair = next(iter(read_manifest(Path(args.manifest))))
        metric = GeometryScorer()
        try:
            r = IsolatedMetric(metric)(pair)
        except Exception as exc:  # infrastructure failures raise (GeometryScorerUnavailableError)
            print(f"preflight: first pair {pair.pair_id} failed: {exc!r}", file=sys.stderr)
            return 1
        finally:
            metric.close()
        if r.skipped:
            print(f"preflight: first pair {pair.pair_id} skipped: {r.skip_reason}", file=sys.stderr)
            return 1
        try:
            finite = math.isfinite(float(r.value))
        except (TypeError, ValueError):
            finite = False
        print(f"preflight: {pair.pair_id} scored, value finite: {finite}", file=sys.stderr)
    print(json.dumps(want))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
