"""CLI: validate a manifest against the canonical pair schema.

Usage::

    gconbench-validate path/to/manifest.jsonl

Exit codes:
    0. all rows validate.
    1. at least one row failed validation.
    2. manifest file not found / bad args.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from gconbench.schema import CanonicalPair
from gconbench.utils.paths import data_root, relative_path_problem


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Validate a gconbench manifest.")
    parser.add_argument("manifest", type=Path, help="Path to manifest.jsonl")
    parser.add_argument("--quiet", action="store_true")
    parser.add_argument("--max-errors", type=int, default=20, help="Print at most N errors.")
    parser.add_argument(
        "--check-exists",
        action="store_true",
        help=(
            "Also verify every referenced image resolves to a file under "
            "GCONBENCH_DATA_ROOT. Off by default so schema/path validation stays "
            "data-free (CI). On, it catches a pruned/desynced dataset before a "
            "metric run wastes hours skipping every pair with FileNotFoundError."
        ),
    )
    args = parser.parse_args(argv)

    if not args.manifest.exists():
        print(f"error: manifest not found: {args.manifest}", file=sys.stderr)
        return 2

    # Resolve the data root once (only when existence-checking) so a row with a
    # well-formed-but-missing path is reported, not silently passed.
    root = data_root() if args.check_exists else None

    count = 0
    errors = 0
    seen_ids: dict[str, int] = {}

    def _err(line_num: int, msg: str) -> None:
        nonlocal errors
        errors += 1
        if errors <= args.max_errors:
            print(f"line {line_num}: {msg}", file=sys.stderr)
        elif errors == args.max_errors + 1:
            print("... (further errors suppressed)", file=sys.stderr)

    with open(args.manifest, encoding="utf-8") as f:
        for line_num, raw in enumerate(f, start=1):
            line = raw.strip()
            if not line:
                continue
            count += 1
            try:
                pair = CanonicalPair.model_validate_json(line)
            except Exception as e:
                _err(line_num, str(e))
                continue

            # pair_id collisions are fatal (docs/schema.md): downstream code
            # keys resume maps and score joins by pair_id, and duplicates
            # silently collapse rows.
            first = seen_ids.setdefault(pair.pair_id, line_num)
            if first != line_num:
                _err(line_num, f"duplicate pair_id {pair.pair_id} (first at line {first})")

            # Paths must be portable, data-root-relative POSIX paths.
            refs = [("input", pair.input.path), ("output", pair.output.path)]
            g = pair.geometry
            for field in ("depth_gt", "normals_gt", "perspective_field_gt", "mask_fg"):
                ref = getattr(g, field)
                if ref is not None:
                    refs.append((f"geometry.{field}", ref.path))
            for label, ref_path in refs:
                problem = relative_path_problem(ref_path)
                if problem:
                    _err(line_num, f"{label}.path {ref_path!r}: {problem}")
                elif root is not None and not (root / ref_path).is_file():
                    _err(
                        line_num,
                        f"{label}.path {ref_path!r}: file not found under data root {root}",
                    )

    if errors:
        print(f"FAIL: {errors}/{count} rows failed validation.", file=sys.stderr)
        return 1
    if not args.quiet:
        print(f"OK: {count} pairs validated.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
