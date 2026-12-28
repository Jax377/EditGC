"""Scene exclusions for the GeoWarp training loaders.

The list lives in configs/training_exclusions.json (repo-relative, resolved from
this file so the same code works from Windows and from WSL). One
key per dataset (KNOWN_DATASETS), each a list of {"scene", "reason", "date"}
entries; scene ids are the dataset's own ids (directory names; MegaDepth the
scene-info stem such as "0015"; HoliCity the panorama id), never paths. Besides
the audit entries the file lists every test slice of the shared matcher/scorer
split (source "shared split", written by scripts/build_shared_split.py, see
shared_split.py). A missing dataset key means "nothing excluded"; a missing
file, an unknown dataset name at the call site, or an unknown key in the file
(a typo such as "blendedMVS", which would otherwise exclude nothing) is an error.
Keys starting with "_" are comments.

Self-contained (json + pathlib) for the WSL training env, like its siblings.
Tested in tests/unit/test_training_exclusions.py.
"""

from __future__ import annotations

import json
from pathlib import Path

EXCLUSIONS_JSON = Path(__file__).resolve().parents[2] / "configs" / "training_exclusions.json"
_REQUIRED = ("scene", "reason", "date")
KNOWN_DATASETS = ("hypersim", "multilum", "blendedmvs", "scannetpp", "megadepth", "holicity")


def load_exclusions(dataset: str, path: Path | None = None) -> dict[str, str]:
    """{scene id: reason} for one dataset key of the exclusions file."""
    if dataset not in KNOWN_DATASETS:
        raise ValueError(f"unknown exclusions dataset {dataset!r}; known: {KNOWN_DATASETS}")
    p = Path(path) if path is not None else EXCLUSIONS_JSON
    data = json.loads(p.read_text(encoding="utf-8"))
    unknown = sorted(k for k in data if not k.startswith("_") and k not in KNOWN_DATASETS)
    if unknown:
        raise ValueError(f"{p}: unknown dataset keys {unknown}; known: {KNOWN_DATASETS}")
    out: dict[str, str] = {}
    for e in data.get(dataset, []):
        missing = [k for k in _REQUIRED if not str(e.get(k, "")).strip()]
        if missing:
            raise ValueError(f"{p}: {dataset} entry {e!r} lacks {missing}")
        out[str(e["scene"])] = str(e["reason"])
    return out


def log_removed(
    dataset: str,
    removed: list[str],
    n_scenes: int,
    n_pairs_removed: int | None = None,
    n_pairs_total: int | None = None,
    unit: str = "pairs",
) -> None:
    """One line per loader construction, so every training log shows the effect
    (pair counts omitted when the loader cannot know them before building)."""
    names = ", ".join(sorted(removed)) if removed else "none"
    pairs = "" if n_pairs_removed is None else f", {n_pairs_removed} of {n_pairs_total} {unit}"
    print(
        f"[exclusions] {dataset}: removed {len(removed)} of {n_scenes} scenes ({names}){pairs}",
        flush=True,
    )
