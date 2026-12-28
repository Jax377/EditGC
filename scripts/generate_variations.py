"""Thin wrapper around ``gconbench.generation.cli.main``.

Equivalent to the installed ``gconbench-generate`` console script; kept here
for symmetry with the other scripts and so it can be invoked without an
editable install.
"""

import sys

from gconbench.generation.cli import main

if __name__ == "__main__":
    sys.exit(main())
