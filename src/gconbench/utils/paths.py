"""Cross-platform path resolution from environment variables.

Never hardcode filesystem paths in metric, adapter, or config code. Everything
filesystem-side resolves through here so the same manifest and code work on
Mac and Windows.
"""

from __future__ import annotations

import os
from pathlib import Path, PurePosixPath, PureWindowsPath


def _env_path(key: str, default: str | None = None) -> Path:
    raw = os.environ.get(key) or default
    if raw is None:
        raise RuntimeError(f"{key} is not set. Export {key} in your shell.")
    return Path(raw).expanduser().resolve()


def data_root() -> Path:
    """Source datasets and processed manifests. Set ``GCONBENCH_DATA_ROOT``."""
    return _env_path("GCONBENCH_DATA_ROOT", default=str(Path.cwd() / "data"))


def runs_root() -> Path:
    """Experiment outputs. Set ``GCONBENCH_RUNS_ROOT``."""
    return _env_path("GCONBENCH_RUNS_ROOT", default=str(Path.cwd() / "runs"))


def weights_root() -> Path:
    """Auxiliary model checkpoints. Set ``GCONBENCH_WEIGHTS_ROOT``."""
    return _env_path("GCONBENCH_WEIGHTS_ROOT", default=str(Path.cwd() / "weights"))


def external_root() -> Path:
    """Metric-backbone clones / per-repo venvs / caches. Set ``GCONBENCH_EXTERNAL_ROOT``.

    Holds source-cloned metric backbones that are not pip packages (e.g.
    PiDiNet). Metric adapters that import from a clone resolve its path through
    here rather than hardcoding one, keeping code path-portable.
    """
    return _env_path("GCONBENCH_EXTERNAL_ROOT", default=str(Path.cwd() / "external"))


def relative_path_problem(rel_path: str | Path) -> str | None:
    """Why ``rel_path`` is not a safe data-root-relative path, or ``None``.

    Checked under BOTH path flavors: on Windows, ``Path('/etc/x')`` is not
    absolute, yet ``data_root() / '/etc/x'`` replaces the data-root path and
    keeps only the drive (``D:\\etc\\x``), escaping the root for reads and
    writes. Conversely a Windows-absolute ``C:\\x`` passes as relative on
    POSIX. Used by ``resolve_in_data`` (hard error) and ``gconbench-validate``.
    """
    s = str(rel_path)
    if not s:
        return "empty path"
    if "\\" in s:
        return "contains backslashes (use POSIX separators; breaks Mac/Windows parity)"
    pw = PureWindowsPath(s)
    if PurePosixPath(s).is_absolute() or pw.is_absolute() or pw.drive or pw.root:
        return "absolute or rooted (must be relative to GCONBENCH_DATA_ROOT)"
    if ".." in PurePosixPath(s).parts:
        return "contains '..' segments"
    return None


def resolve_in_data(rel_path: str | Path) -> Path:
    """Resolve a manifest-relative path to an absolute filesystem path."""
    problem = relative_path_problem(rel_path)
    if problem:
        raise ValueError(f"unsafe manifest path {str(rel_path)!r}: {problem}")
    return data_root() / Path(rel_path)
