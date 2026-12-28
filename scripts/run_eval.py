"""Thin wrapper around the gconbench eval CLI.

Prefer the installed console script ``gconbench-eval``; this exists so the
metric runner is also reachable as ``python scripts/run_eval.py``. All argument
parsing lives in :mod:`gconbench.eval.cli`.
"""

from __future__ import annotations

import sys

from gconbench.eval.cli import main

if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
