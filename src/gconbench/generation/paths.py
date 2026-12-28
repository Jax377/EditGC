"""Deterministic output path scheme for generation runs.

Layout under ``GCONBENCH_DATA_ROOT``::

    {output_subdir}/{provider_id}/{run_id}/{preset_name}/{safe_item_id}-{h8}__sNN.png

``safe_item_id`` replaces any character outside ``[A-Za-z0-9._-]`` with ``__``
so that item ids containing forward slashes (e.g. ``"holicity/scene_0001"``)
do not silently create nested directories. The substitution alone is
many-to-one (``"a/b"``, ``"a b"``, and the literal ``"a__b"`` all collapse to
``"a__b"``), which would let two distinct items silently overwrite each
other's output while keeping distinct pair_ids; ``h8`` is the first 8 hex
chars of sha256 of the *raw* item id, making the mapping injective.
"""

from __future__ import annotations

import hashlib
import re
from pathlib import PurePosixPath

_UNSAFE = re.compile(r"[^A-Za-z0-9._-]")


def _safe_segment(value: str) -> str:
    digest = hashlib.sha256(value.encode("utf-8")).hexdigest()[:8]
    return f"{_UNSAFE.sub('__', value)}-{digest}"


def output_rel_path(
    *,
    output_subdir: str,
    provider_id: str,
    run_id: str,
    preset_name: str,
    item_id: str,
    sample_idx: int,
) -> str:
    """Return a POSIX-style relative path. Always relative to ``data_root()``."""
    safe = _safe_segment(item_id)
    return str(
        PurePosixPath(output_subdir)
        / provider_id
        / run_id
        / preset_name
        / f"{safe}__s{sample_idx:02d}.png"
    )


__all__ = ["output_rel_path"]
