"""Editable-install symmetric entry point for the GConBench viewer.

Mirrors the ``gconbench-view`` console script declared in ``pyproject.toml``.
Use this when developing the viewer from a checked-out repo without a fresh
install.
"""

from __future__ import annotations

import sys

from gconbench.viewer.__main__ import main

if __name__ == "__main__":
    sys.exit(main())
