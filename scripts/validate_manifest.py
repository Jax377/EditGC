"""Thin wrapper around ``gconbench.data.validate.main``.

Equivalent to the installed ``gconbench-validate`` console script; kept here
for symmetry with the other scripts and so it can be invoked without an
editable install.
"""

import sys

from gconbench.data.validate import main

if __name__ == "__main__":
    sys.exit(main())
