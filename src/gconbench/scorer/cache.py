"""On-disk cache of scorer examples: the matcher's maps and the targets, one file per pair.

``{cache}/{stem}.npz`` holds ``disp_ab``, ``cert_ab``, ``disp_ba``, ``cert_ba`` (float16
for training caches, float32 where scores must equal the metric's) and ``target_ab``,
``target_ba`` (uint8: 0 preserved, 1 violated, 255 no loss). ``{cache}/index.jsonl``
has one json record per pair (recipe, scene, construction parameters, the matcher tag,
the shipped median readout at dump time); a record is appended only after its npz is
in place, so the index never names a missing file and a killed dump resumes by stem.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import numpy as np

from gconbench.scorer.builder.targets import IGNORE
from gconbench.scorer.maps import MAP_KEYS

INDEX = "index.jsonl"
__all__ = ["IGNORE", "INDEX", "read_entry", "read_index", "write_entry"]


def write_entry(
    cache: Path,
    stem: str,
    maps: dict[str, np.ndarray],
    target_ab: np.ndarray,
    target_ba: np.ndarray,
    record: dict[str, Any],
    dtype: str = "float16",
) -> None:
    cache = Path(cache)
    cache.mkdir(parents=True, exist_ok=True)
    arrays = {k: np.asarray(maps[k]).astype(dtype) for k in MAP_KEYS}
    arrays["target_ab"] = np.asarray(target_ab, dtype=np.uint8)
    arrays["target_ba"] = np.asarray(target_ba, dtype=np.uint8)
    tmp = cache / f"{stem}.tmp.npz"
    np.savez_compressed(tmp, **arrays)
    os.replace(tmp, cache / f"{stem}.npz")
    rec = dict(record, stem=stem)
    with (cache / INDEX).open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(rec, sort_keys=True) + "\n")


def read_index(cache: Path) -> list[dict[str, Any]]:
    """All records, in write order; an unterminated last line (killed writer) is dropped."""
    p = Path(cache) / INDEX
    if not p.is_file():
        return []
    raw = p.read_text(encoding="utf-8")
    lines = raw.split("\n")
    if not raw.endswith("\n"):
        lines = lines[:-1]
    return [json.loads(line) for line in lines if line.strip()]


def read_entry(cache: Path, stem: str) -> dict[str, np.ndarray]:
    """Maps as float32 and targets as uint8 of one cached pair."""
    with np.load(Path(cache) / f"{stem}.npz") as z:
        out = {k: np.asarray(z[k], dtype=np.float32) for k in MAP_KEYS}
        out["target_ab"] = np.asarray(z["target_ab"], dtype=np.uint8)
        out["target_ba"] = np.asarray(z["target_ba"], dtype=np.uint8)
    return out
