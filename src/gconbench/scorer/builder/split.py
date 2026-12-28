"""The shared training-exclusion list, read through the matcher trainers' own module.

Read ``configs/training_exclusions.json`` with the same parser as the matcher
trainers (``scripts/training/training_exclusions.py``). Loading it by path
allows the trainers to run without this package installed.
"""

from __future__ import annotations

import importlib.util
from functools import lru_cache
from pathlib import Path
from types import ModuleType

from gconbench.scorer.builder.core import ExcludedSceneError

_REPO = Path(__file__).resolve().parents[4]
_MODULE_PATH = _REPO / "scripts" / "training" / "training_exclusions.py"
_SPLIT_MODULE_PATH = _REPO / "scripts" / "training" / "shared_split.py"


def _load_by_path(name: str, path: Path) -> ModuleType:
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load {path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@lru_cache(maxsize=1)
def _module() -> ModuleType:
    return _load_by_path("_gconbench_training_exclusions", _MODULE_PATH)


@lru_cache(maxsize=1)
def _split_module() -> ModuleType:
    return _load_by_path("_gconbench_shared_split", _SPLIT_MODULE_PATH)


def holicity_panorama(crop_id: str) -> str:
    """The panorama (the scene id of the exclusion list) of a HoliCity crop id, parsed
    by the shared split's own ``holicity_panorama``."""
    return _split_module().holicity_panorama(crop_id)


@lru_cache(maxsize=64)
def _cached(dataset: str, path: str | None) -> dict[str, str]:
    return dict(_module().load_exclusions(dataset, Path(path) if path else None))


def excluded_scenes(dataset: str, path: Path | None = None) -> dict[str, str]:
    """{scene: reason} for one dataset key of the shared exclusion list."""
    return dict(_cached(dataset, str(path) if path is not None else None))


def check_scene_allowed(dataset: str, scene: str, path: Path | None = None) -> None:
    """Raise :class:`ExcludedSceneError` if ``scene`` is on the list for ``dataset``."""
    reason = _cached(dataset, str(path) if path is not None else None).get(scene)
    if reason is not None:
        raise ExcludedSceneError(f"{dataset} scene {scene!r} is excluded from training: {reason}")
