"""Paths of scorer artefacts (caches, heads, evaluations): relative to the runs root.

A relative path given to a scorer CLI or to the metric's head variable means
``$GCONBENCH_RUNS_ROOT/<path>``, never the working directory, so the trainer writes
the head where the metric looks for it whichever directory the job starts in.
"""

from __future__ import annotations

from pathlib import Path

from gconbench.utils.paths import runs_root


def runs_path(p: str | Path) -> Path:
    """``p`` itself if absolute, else ``runs_root() / p``."""
    q = Path(p)
    return q if q.is_absolute() else runs_root() / q
