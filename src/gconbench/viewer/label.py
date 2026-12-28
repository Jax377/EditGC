"""``gconbench-label --set <name>``: open the blind label page for one label set.

Place a local ``queue.json`` in the selected label directory.
Submissions append to ``labels.jsonl``. The distribution includes neither
queues nor annotations.
"""

from __future__ import annotations

import argparse

from gconbench.utils.paths import runs_root
from gconbench.viewer.label_server import run_label_server


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="gconbench-label", description=__doc__)
    p.add_argument("--set", required=True, help="label set name under runs/_labels/")
    p.add_argument("--port", type=int, default=0)
    p.add_argument("--no-open", action="store_true", help="do not open a browser tab")
    args = p.parse_args(argv)
    label_dir = runs_root() / "_labels" / args.set
    if not (label_dir / "queue.json").is_file():
        p.error(f"no queue at {label_dir / 'queue.json'}; supply a local label queue for this set")
    run_label_server(label_dir, port=args.port, open_browser=not args.no_open)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
